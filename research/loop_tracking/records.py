"""Offline receipts and split interlocks."""
import json
import os
from pathlib import Path
from tracefixer.schema import sha256_file, verify_receipt, write_receipt

HERE = Path(__file__).resolve().parent
WORK = Path(os.environ.get("TRACK_WORK", "work"))
N = 64
TRAIN = 96


def read(key):
    path = HERE / (key + ".json")
    if not verify_receipt(path)[0]:
        raise ValueError(key)
    return json.loads(path.read_bytes())


def emit(key, **fields):
    path = HERE / (key + ".json")
    if path.exists():
        raise FileExistsError(path)
    print(key, write_receipt(path, fields))


def sources(*names):
    return {f: sha256_file(HERE / f) for f in ("DESIGN.md", "records.py", *names)}


def authorize(split, role, source):
    if split not in ("cal", "test"):
        raise ValueError(split)
    if split == "test":
        gate = read("gate")
        assert gate["report"]["verdict"] == "READY_FOR_CONFIRMATION"
        cal = read(role + "-cal")
        assert gate[role] == cal["receipt_sha256"] and cal["source"] == source
    if (HERE / f"{role}-{split}.json").exists():
        raise FileExistsError(split)
    WORK.mkdir(parents=True, exist_ok=True)
