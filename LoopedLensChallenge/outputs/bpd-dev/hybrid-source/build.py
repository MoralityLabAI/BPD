"""Build one host-bound L5/L6 research entry, or inspect/export its exact layer-17 factors."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import zipfile

import torch
from safetensors.torch import load_file, save

STAGES = ("L5", "L6")
MIXED = (17, 29, 41)
DIRECT_CODA = (12, 24, 36)
DIRECT_LOGIT = (42, 44, 46, 47)
VISITS = tuple(sorted((*MIXED, *DIRECT_CODA, *DIRECT_LOGIT)))
VOCAB = 200058
MAX_ZIP = 200_000_000
BPD_FIT = Path("outputs/BPD/mechinterp/bpd/experiments/inkling_loop_lens/lens_ladder/evidence/fit")
CHECKPOINT_SHA = "65e60f51aa1284d4fb022584908c315270334d991828bb774af60584523539d1"
TOKENIZER_SHA = "7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6"


def digest(payload):
    return hashlib.sha256(payload).hexdigest()


def replacement(source, old, new):
    assert source.count(old) == 1
    return source.replace(old, new)


def patch_main(source):
    source = replacement(source, b"import lenses\n", b"import hybrid\nimport lenses\n")
    source = replacement(source, b"import questions\n", b"""import questions
from entry_config import HUB_REPO, HUB_REVISION, STAGE, WEIGHT_NAME, WEIGHT_SHA256
""")
    source = replacement(source, b"nnsight.register(lenses)", b"nnsight.register(hybrid)\nnnsight.register(lenses)")
    marker = b"    with model.session(remote=True):\n"
    source = replacement(source, marker, b"""    repository = HUB_REPO
    revision = HUB_REVISION
    filename = WEIGHT_NAME
    checksum = WEIGHT_SHA256
    token = os.environ.get("HF_TOKEN")
    stage = STAGE
    with model.session(remote=True):
        bpd_weights = hybrid.fetch_frozen(repository, filename, revision, checksum, token)
""")
    return replacement(source, b"                        if visit in CODA_TRANSLATOR:\n", b"""                        if visit in (17, 29, 41):
                            coda_scores = lenses.coda_lens(model, state, position)
                            translated = hybrid.translate(state[0, position], bpd_weights, stage, visit)
                            bpd_scores = lenses.logit_lens(model, translated)
                            scores = hybrid.probabilities(coda_scores, bpd_scores)
                        elif visit in CODA_TRANSLATOR:
""")


def inventory(previous, sprint, stage):
    source_dir = sprint / "outputs/coda-source"
    reg = json.loads((sprint / "outputs/original-local-freeze.json").read_bytes())
    base = {name: (source_dir / name).read_bytes() for name in ("main.py", "lenses.py", "questions.py")}
    parent_hashes = {name: digest(data) for name, data in base.items()}
    assert parent_hashes == reg["arms"]["B"]["False"] and tuple(reg["challenger"]) == VISITS
    source = previous / BPD_FIT / "layer17.safetensors"
    manifest = source.with_name("freeze.json")
    freeze = json.loads(manifest.read_bytes())
    assert freeze["native_sha256"] == CHECKPOINT_SHA and freeze["tokenizer_sha256"] == TOKENIZER_SHA
    source_sha = digest(source.read_bytes())
    assert source_sha == freeze["files"][source.name]
    state = load_file(source, device="cpu")
    prefixes = ["bpd.bridge"] + [f"bpd.{stage}.{i}" for i in range(3)]
    names = [prefix + "." + part for prefix in prefixes for part in ("W", "b")]
    if stage == "L6":
        names.extend(f"bpd.square_center.{i}" for i in range(3))
    selected = {key: state[key].contiguous() for key in sorted(names)}
    assert all(t.dtype == torch.float32 and torch.isfinite(t).all().item() for t in selected.values())
    payload = save(selected)
    factor_hashes = {key: {"shape": list(t.shape), "dtype": "float32",
                           "raw_tensor_sha256": digest(t.view(torch.uint8).numpy().tobytes())}
                     for key, t in selected.items()}
    receipt = dict(stage=stage, mixed_visits=MIXED, direct_coda_visits=DIRECT_CODA,
                   direct_native_logit_visits=DIRECT_LOGIT, model_text_vocabulary=VOCAB,
                   readout_rule="The organizer permits native coda attention and probability averaging for one visit and one read position.",
                   probability_rule="0.5 * (softmax(coda[0:200058].float()) + softmax(bpd[0:200058].float()))",
                   checkpoint_sha256=CHECKPOINT_SHA, tokenizer_sha256=TOKENIZER_SHA,
                   source_coda_sha256=parent_hashes, source_layer17_sha256=source_sha,
                   source_freeze_sha256=digest(manifest.read_bytes()), weight_bytes=len(payload),
                   weight_sha256=digest(payload), tensors=factor_hashes)
    return base, payload, receipt


def build(base, receipt, sprint, destination, repo, revision, filename):
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repo):
        raise ValueError("provide the authorized Hugging Face model repository")
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("provide the immutable Hugging Face revision")
    if not re.fullmatch(r"[A-Za-z0-9_.-]+\.safetensors", filename):
        raise ValueError("provide the standalone safe tensor filename")

    cfg = {"STAGE": receipt["stage"], "HUB_REPO": repo, "HUB_REVISION": revision,
           "WEIGHT_NAME": filename, "WEIGHT_SHA256": receipt["weight_sha256"]}
    own = Path(__file__).resolve().parent
    code = dict(base, **{
        "main.py": patch_main(base["main.py"]),
        "hybrid.py": (own / "hybrid.py").read_bytes(),
        "entry_config.py": "".join(f"{key} = {value!r}\n" for key, value in cfg.items()).encode(),
        "LICENSE": (sprint / "outputs/submission/LICENSE").read_bytes(),
    })
    for name, data in code.items():
        if name.endswith(".py"):
            compile(data, name, "exec")
    assert code["lenses.py"] == base["lenses.py"] and code["questions.py"] == base["questions.py"]
    destination.mkdir(parents=True, exist_ok=False)
    src = destination / "submission"
    src.mkdir()
    for name, data in code.items():
        (src / name).write_bytes(data)
    zipped = destination / "entry.zip"
    with zipfile.ZipFile(zipped, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, data in sorted(code.items()):
            info = zipfile.ZipInfo(name, (2026, 12, 5, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, data)
    assert zipped.stat().st_size < MAX_ZIP
    with zipfile.ZipFile(zipped) as archive:
        assert archive.testzip() is None and set(archive.namelist()) == set(code)
    compiled = dict(receipt, hub_repository=repo, hub_revision=revision, hub_filename=filename,
                    remote_verified=False, entry_zip_bytes=zipped.stat().st_size,
                    entry_zip_sha256=digest(zipped.read_bytes()),
                    entry_sha256={name: digest(data) for name, data in code.items()})
    (destination / "build-receipt.json").write_text(json.dumps(compiled, indent=2)+"\n", encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("previous", type=Path)
    p.add_argument("stage", choices=STAGES)
    modes = p.add_mutually_exclusive_group()
    modes.add_argument("--output", type=Path)
    modes.add_argument("--export-weights", type=Path)
    p.add_argument("--hub-repo")
    p.add_argument("--hub-revision")
    p.add_argument("--hub-filename")
    args = p.parse_args()
    torch.set_num_threads(4)
    sprint = next(parent for parent in Path(__file__).resolve().parents
                  if (parent/"outputs/coda-source/main.py").is_file())
    base, payload, receipt = inventory(args.previous.resolve(), sprint, args.stage)
    if args.output:
        if any(v is None for v in (args.hub_repo, args.hub_revision, args.hub_filename)):
            p.error("--output requires --hub-repo, --hub-revision and --hub-filename")
        build(base, receipt, sprint, args.output.resolve(), args.hub_repo, args.hub_revision, args.hub_filename)
    elif args.export_weights:
        with args.export_weights.open("xb") as stream:
            stream.write(payload)
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
