"""Normalize only pinned SWL01 public prompts to the native tokenizer."""
import argparse
import hashlib
import json
from pathlib import Path

from tokenizers import Tokenizer

TOKENIZER_SHA = "7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6"


def sha(data):
    return hashlib.sha256(data).hexdigest()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("train", "evaluation"))
    args = p.parse_args()
    sprint = Path(__file__).resolve().parents[2]
    out = sprint / "outputs/swl01/local"
    bank = sprint / "outputs/swl01/bank/public"
    source = bank / ("train_calibration.jsonl" if args.phase == "train" else "evaluation.jsonl")
    if args.phase == "evaluation":
        for frozen in (out / "frozen/frozen.json", out / "feature-selection.json"):
            assert isinstance(json.loads(frozen.read_bytes()), dict)
    bank_manifest = json.loads((bank.parent / "manifest.json").read_bytes())
    source_bytes = source.read_bytes()
    assert bank_manifest["files"]["public\\" + source.name] == sha(source_bytes)
    tok_file = Path.home() / ".cache/huggingface/hub/models--thinkingmachines--Inkling-2-Mini/snapshots/fcd43a4241eb71e9f56f5f4d4bb125438cc613d9/tokenizer.json"
    assert sha(tok_file.read_bytes()) == TOKENIZER_SHA
    tokenizer = Tokenizer.from_file(str(tok_file))
    rows = []
    for line in source_bytes.splitlines():
        row = json.loads(line)
        prompt = row.pop("model_input")
        ids = tokenizer.encode(prompt, add_special_tokens=False).ids
        rows.append({**row, "id": row["case_id"], "input_ids": ids, "read_position": len(ids)-1,
                     "prompt_sha256": sha(prompt.encode()), "token_ids_sha256": sha(json.dumps(ids, separators=(",", ":")).encode())})
    assert len(rows) == (64 if args.phase == "train" else 24)
    dest = sprint / "work/swl-local" / f"inputs-{args.phase}.jsonl"
    tmp = dest.with_suffix(".partial")
    tmp.write_bytes(b"".join((json.dumps(row, ensure_ascii=False)+"\n").encode() for row in rows))
    tmp.replace(dest)
    print(dest, len(rows), min(len(r["input_ids"]) for r in rows), max(len(r["input_ids"]) for r in rows))
