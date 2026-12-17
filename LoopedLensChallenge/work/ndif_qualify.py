"""Run only official public practice with the three local entries and an isolated scorer."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

parser = argparse.ArgumentParser()
parser.add_argument("previous", type=Path)
parser.add_argument("credential_file", type=Path)
parser.add_argument("out", type=Path)
parser.add_argument("--mode", choices=("practice","development","finite","finite-dev","map"), default="practice")
args = parser.parse_args()
up = args.previous.resolve()
starter = up / "work/starter"
development = args.mode in ("development","finite-dev")
data = up / "work/diagnostics/development/inputs" if development else starter / ".leaderboard/data/practice/inputs"
reg = json.loads((up / "outputs/LoopedTransformers/research_gym/looped_lens_phase1/evidence/registration.json").read_bytes())
env = {k:v for k,v in os.environ.items() if k not in {"HF_TOKEN","OPENAI_API_KEY","OPENROUTER_API_KEY","TINKER_API_KEY"}}
setting = next(line for line in args.credential_file.read_text().splitlines() if "set_default_api_key(" in line)
key = re.search(r"\b[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}\b", setting).group()
out = args.out.resolve()
out.mkdir(parents=True, exist_ok=False)
if development:
    assert hashlib.sha256((data/"questions.jsonl").read_bytes()).hexdigest() == reg["data"]["development/inputs"]
if args.mode == "finite":
    first = (data/"questions.jsonl").read_bytes().splitlines()[0]
    data = out/"inputs"
    data.mkdir()
    (data/"questions.jsonl").write_bytes(first+b"\n")
env.update(NDIF_API_KEY=key, NDIF_HOST="https://api.ndif.us", MODEL_ID="thinkingmachines/Inkling-2-Mini",
           DATASET_NAME=args.mode, DATASET_PATH=str(data), PYTHONIOENCODING="utf-8", PYTHONUTF8="1",
           HF_TOKEN_PATH=str(out/"unused-hf-token"), HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
           PYTHONDONTWRITEBYTECODE="1", LENS_EVAL_JUDGE="string-match")
ids = [json.loads(line)["id"] for line in (data/"questions.jsonl").read_bytes().splitlines()]
if args.mode == "map":
    original = up/"outputs/LoopedTransformers/research_gym/looped_lens_phase1/verify_deployment.py"
    probe = out/"verify_deployment.py"
    probe.write_bytes(original.read_bytes())
    (out/"evidence").mkdir()
    then = time.monotonic()
    task = subprocess.run([str(starter/".venv/Scripts/python.exe"),str(probe)],env=env,cwd=out,
                          stdout=subprocess.PIPE,stderr=subprocess.STDOUT,encoding="utf-8",errors="replace")
    (out/"runtime.json").write_text(json.dumps(dict(exit_code=task.returncode,seconds=time.monotonic()-then,
        source_sha256=hashlib.sha256(probe.read_bytes()).hexdigest())),encoding="utf-8")
    safe = task.stdout.replace(key,"[redacted]")
    (out/"run.log").write_text(safe,encoding="utf-8")
    print(safe[-600:].encode("ascii","replace").decode())
    sys.exit(task.returncode)
for arm in "ABC":
    directory = up / "work/measured/arms" / f"{arm}-False"
    for name, expected in reg["arms"][arm]["False"].items():
        assert hashlib.sha256((directory/name).read_bytes()).hexdigest() == expected
    target = out/arm
    target.mkdir()
    if args.mode in ("finite","finite-dev"):
        audit = target/"audit-source"
        audit.mkdir()
        for name in reg["arms"][arm]["False"]:
            source = (directory/name).read_bytes()
            if name == "main.py":
                marker = b"per_visit.append(scores.float().topk(TOP).indices.cpu())"
                assert source.count(marker) == 1
                source = source.replace(marker, b"assert scores.ndim == 1 and scores.numel() >= 200058 and torch.isfinite(scores).all().item()\n                        "+marker)
            (audit/name).write_bytes(source)
        directory = audit
    env["OUTPUT_DIR"] = str(target)
    then = time.monotonic()
    task = subprocess.run([str(starter/".venv/Scripts/python.exe"), "main.py"], cwd=directory, env=env,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding="utf-8",errors="replace")
    safe = task.stdout.replace(key,"[redacted]")
    (target/"run.log").write_text(safe,encoding="utf-8")
    seconds = time.monotonic()-then
    (target/"runtime.json").write_text(json.dumps(dict(seconds=seconds,exit_code=task.returncode)),encoding="utf-8")
    if task.returncode:
        print(safe[-1700:],flush=True)
        sys.exit(task.returncode)
    rows = [json.loads(line) for line in (target/"readouts.jsonl").read_bytes().splitlines()]
    assert [row["id"] for row in rows] == ids
    for row in rows:
        assert [r["layer"] for r in row["readouts"]] == reg["baseline" if arm=="A" else "challenger"]
        assert all(len(r["tokens"])==10 and all(isinstance(t,str) and 0<len(t)<=64 for t in r["tokens"]) for r in row["readouts"])
    print(arm,len(rows),round(seconds,2),"seconds",flush=True)
