"""Common offline bindings. The monitor itself has no project imports."""
from pathlib import Path
import json
from records import HERE as PRIOR, WORK as BASE, sha256_file, verify_receipt, write_receipt

HERE = Path(__file__).resolve().parent
WORK = BASE / "blind"
COUNT = {"dev": 64, "test": 128}
K = 32


def get(tag, folder=HERE):
    path = folder / f"{tag}.json"
    if not verify_receipt(path)[0]:
        raise ValueError(tag)
    return json.loads(path.read_bytes())


def emit(tag, **payload):
    file = HERE / (tag+".json")
    if file.exists():
        raise FileExistsError(file)
    print(tag, write_receipt(file, payload))


def pins(*files):
    return {n: sha256_file(HERE/n) for n in ["study.py", "PROTOCOL.md", *files]}


def start(role, split, source):
    if split not in COUNT or (HERE / f"{role}-{split}.json").exists():
        raise ValueError((role, split))
    if split == "test":
        gate = get("gate")
        frozen = get("lock")
        assert frozen["gate"] == gate["receipt_sha256"]
        assert gate["report"]["verdict"] == "READY_FOR_CONFIRMATION"
        assert get(role+"-dev")["source"] == source
        assert frozen[role] == get(role+"-dev")["receipt_sha256"]
    WORK.mkdir(parents=True, exist_ok=True)
