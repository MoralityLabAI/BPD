"""Fetch the user-pinned SWL01 implementation and verify every retrieved Git blob."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

import requests


REV = "b77bbb3cdb72f5153e599b5980c06d8a22cb8e1a"
TOP = "tournament/storyworld_sae"
ROOT = Path(__file__).resolve().parents[1]
LOCAL = ROOT / "work/swl01-source"
API = "https://api.github.com/repos/MoralityLabAI/BPD"


def fetch_one(row):
    raw = requests.get(f"https://raw.githubusercontent.com/MoralityLabAI/BPD/{REV}/{row['path']}",timeout=25)
    raw.raise_for_status()
    data = raw.content
    assert hashlib.sha1(f"blob {len(data)}\0".encode()+data).hexdigest()==row["sha"]
    target = LOCAL/row["path"]
    target.parent.mkdir(parents=True,exist_ok=True)
    target.write_bytes(data)
    return row["path"], {"git_blob":row["sha"],"sha256":hashlib.sha256(data).hexdigest(),"bytes":len(data)}


def main():
    r = requests.get(f"{API}/git/trees/{REV}",params={"recursive":1},timeout=35)
    r.raise_for_status()
    tree = r.json()
    assert tree["sha"]==REV and not tree["truncated"]
    folders = (TOP+"/gym/", TOP+"/tests/")
    names = {TOP+"/"+n for n in ("README.md","ASTRA_RUNBOOK.md","REGISTRATION.json","validate.py","requirements.txt")}
    names.add("AGENTS.md")
    subset = [row for row in tree["tree"] if row["type"]=="blob" and (
        row["path"] in names or (row["path"].startswith(folders) and row["path"].endswith((".py",".md"))))]
    with ThreadPoolExecutor(max_workers=8) as pool:
        files = dict(pool.map(fetch_one,subset))
    out = ROOT/"outputs/swl01"
    out.mkdir(parents=True,exist_ok=True)
    (out/"source.json").write_bytes((json.dumps({"commit":REV,"pull_request":250,"files":files},indent=2)+"\n").encode())
    print(sorted(files))


if __name__=="__main__":
    main()
