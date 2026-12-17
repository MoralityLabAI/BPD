"""Verify native receipts against raw pilot rankings and export model-free evidence."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from shutil import copyfile
from zipfile import ZipFile

from .. import reference
from .registration import integer
from .worlds import FAMILIES, SEEDS, canonical_bytes, file_hash, read_jsonl


def verify(seed, root):
    base=root/f"seed-{seed}"
    registration=json.loads((root/"registration.json").read_bytes())
    outcomes=read_jsonl(base/"pilot.jsonl")
    raw=json.loads((base/"pilot-report.json").read_bytes())
    receipt=json.loads((base/"receipt.json").read_bytes())
    assert receipt["registration"]==file_hash(root/"registration.json")
    assert len(receipt["history"])==32 and [r["root"] for r in receipt["history"]]==registration["native_update_roots"]
    assert set(receipt["snapshots"])=={"0","8","32"} and all(d["parity"]==0 for d in receipt["snapshots"].values())
    assert reference.score(outcomes,96)==raw["reference"]
    with ZipFile(base/"rankings.zip") as archive:
        records=[json.loads(line) for line in archive.read("rankings.jsonl").splitlines()]
    by_key={}
    for r in records:
        key=r["world_id"],r["variant"],r["arm"],r["visit"]
        assert key not in by_key and integer(r["tokens"][0])==r["value"]
        assert len(r["token_ids"])==len(set(r["token_ids"]))==len(r["tokens"])==10
        assert r["correct"]==(r["target_token_id"] is not None and r["value"]==r["target"])
        if r["rank"] is not None and r["rank"]<=10:
            assert integer(r["tokens"][r["rank"]-1])==r["target"]
        by_key[key]=r
    changes=defaultdict(lambda:defaultdict(list))
    for row in outcomes:
        rid=row["world_id"]
        for v in row["variants"]:
            for arm,p in v["predictions"].items():
                raw_row=by_key[rid,v["id"],arm,29]
                assert p==dict(token_id=raw_row["token_ids"][0],value=raw_row["value"])
            for control in ("svd","affine"):
                a,b=(by_key[rid,v["id"],arm,29]["correct"] for arm in ("bpd",control))
                if a!=b: changes[control]["gains" if a else "losses"].append([rid,v["id"]])
    return dict(primary=raw["reference"],qualification=dict(first_block_seconds=receipt["first_block_seconds"],
                peak_bytes=receipt["peak_bytes"],checkpoints=receipt["snapshots"]),changes=changes,all_arms=raw["secondary"])


def main(source,output):
    output.mkdir(exist_ok=True,parents=True)
    summary={str(seed):verify(seed,source) for seed in SEEDS}
    registration=json.loads((source/"registration.json").read_bytes())
    for s,v in registration["cohorts"].items(): assert file_hash(source/(s+".jsonl"))==v
    for name in ("registration.json","resolution-input.json","resolution.json","pilot-lock.json","fit-capture.json","tune-capture.json","pilot-capture.json"):
        copyfile(source/name,output/name)
    for seed in SEEDS:
        dest=output/f"seed-{seed}"
        dest.mkdir(exist_ok=True)
        for name in ("receipt.json","selection.json","rankings.zip","pilot.jsonl","pilot-report.json"):
            copyfile(source/f"seed-{seed}"/name,dest/name)
    (output/"summary.json").write_bytes(canonical_bytes(summary))
    files=(f for f in sorted(output.rglob("*")) if f.is_file() and f.name!="SHA256SUMS")
    (output/"SHA256SUMS").write_bytes("".join(f"{file_hash(f)}  {f.relative_to(output).as_posix()}\n" for f in files).encode())
    print("Verified all three native pilot reports and exported model-free receipts.")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--work",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    main(args.work,args.out)
