"""Run the exact accepted entry on the same public development questions in this round."""

import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT.parents[1] / "2026-12-04/deadline-saturday-dec-5-7-59"
entry = ROOT / "outputs/submission"
target = ROOT / "work/bpd-dev/fresh-incumbent"
target.mkdir(parents=True, exist_ok=True)
data = OLD / "work/diagnostics/development/inputs"
freeze = json.loads((ROOT / "outputs/original-local-freeze.json").read_bytes())
assert (
    hashlib.sha256((data / "questions.jsonl").read_bytes()).hexdigest()
    == freeze["data"]["development/inputs"]
)
files = json.loads((ROOT / "outputs/submission-hashes.json").read_bytes())[
    "files_sha256"
]
assert all(
    hashlib.sha256((entry / k).read_bytes()).hexdigest() == v for k, v in files.items()
)
line = next(
    l for l in Path(sys.argv[1]).read_text().splitlines() if "set_default_api_key(" in l
)
key = re.search(
    r"\b[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}\b", line
).group()
env = {
    k: v
    for k, v in os.environ.items()
    if k not in {"HF_TOKEN", "OPENAI_API_KEY", "OPENROUTER_API_KEY", "TINKER_API_KEY"}
}
env.update(
    NDIF_API_KEY=key,
    NDIF_HOST="https://api.ndif.us",
    DATASET_NAME="development",
    MODEL_ID="thinkingmachines/Inkling-2-Mini",
    DATASET_PATH=str(data),
    OUTPUT_DIR=str(target),
    HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
    PYTHONDONTWRITEBYTECODE="1",
    PYTHONUTF8="1",
    PYTHONIOENCODING="utf-8",
)
start = time.monotonic()
proc = subprocess.run(
    [sys.executable, "main.py"], cwd=entry, env=env, capture_output=True
)
if proc.returncode:
    msg = (
        (proc.stdout + proc.stderr)
        .decode("utf-8", errors="replace")
        .replace(key, "[redacted]")
    )
    print(msg[-1200:])
    raise SystemExit(proc.returncode)
raw = (target / "readouts.jsonl").read_bytes()
receipt = {
    "seconds": time.monotonic() - start,
    "readouts_sha256": hashlib.sha256(raw).hexdigest(),
    "rows": len(raw.splitlines()),
    "entry_files_sha256": files,
    "bank_sha256": freeze["data"]["development/inputs"],
}
assert receipt["rows"] == 72
out = ROOT / "outputs/bpd-dev"
(out / "fresh-incumbent-readouts.jsonl").write_bytes(raw)
(out / "fresh-incumbent.json").write_bytes(
    (json.dumps(receipt, indent=2) + "\n").encode()
)
print(json.dumps(receipt))
