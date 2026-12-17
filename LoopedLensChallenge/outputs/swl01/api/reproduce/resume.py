"""Continue the frozen low-cap plan without replaying any completed evaluation request."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path

from run import OUT, TZ, Sampler, digest, evaluate, jobs, public_prompt, write


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--key-file", type=Path)
    p.add_argument("--stop", default="19:40")
    args = p.parse_args()
    assert (OUT/"higher-cap-summary.json").is_file()
    wire = OUT/"raw-requests.jsonl"
    outcomes = OUT/"case-outcomes.jsonl"
    previous = [json.loads(line) for line in wire.read_bytes().splitlines()]
    prior_outcomes = [json.loads(line) for line in outcomes.read_bytes().splitlines()]
    assert sum(row["split"]=="evaluation" for row in prior_outcomes)==144
    seen = {row["case_id"] for row in previous}
    plan = json.loads((OUT/"request-plan.json").read_bytes())
    roster = jobs(("evaluation","calibration","train"))
    assert len(roster)==len(plan["staged_cases"])
    todo = []
    for (world,stage,cond), cell in zip(roster,plan["staged_cases"],strict=True):
        cid = f"{world.root_id}/E{stage}/{cond}"
        assert cid==cell["case_id"] and digest(public_prompt(world,stage,cond).encode())==cell["prompt_sha256"]
        if world.split != "evaluation" and cid not in seen:
            todo.append((world,stage,cond,cid))
    skip = todo.pop(0)
    write(OUT/"primary-resume.json", dict(skipped_unknown_inflight_case_id=skip[-1],
        reason="The switch to the separate diagnostic interrupted the first possibly in-flight calibration request.",
        attempted_ids_never_repeated=True, preserved_effort="low", preserved_cap=512,
        declared_candidate_case_ids=[row[-1] for row in todo], previous_wire_requests=len(previous)))
    key = os.environ.get("TINKER_API_KEY")
    if not key and args.key_file:
        key = args.key_file.read_text(encoding="utf-8-sig").strip()
        if key.startswith("TINKER_API_KEY="):
            key = key.split("=",1)[1].strip().strip("'\"")
    assert key and len(key)>=12 and not any(ch.isspace() for ch in key)
    h,m=map(int,args.stop.split(":"))
    stop=datetime.now(TZ).replace(hour=h,minute=m,second=0,microsecond=0)
    sampler=Sampler(key,wire,stop)
    completed=0
    for world,stage,cond,cid in todo:
        if sampler.halt_status or datetime.now(TZ)>=stop:
            break
        row=evaluate(sampler,world,stage,cond)
        assert row["case_id"] == cid
        with outcomes.open("a",encoding="utf-8") as stream:
            stream.write(json.dumps(row,allow_nan=False)+"\n")
        completed+=1
        if completed%6==0:
            print("Additional calibration/train cells:",completed,flush=True)
    print("Primary continuation completed cells:",completed,flush=True)


if __name__=="__main__":
    main()
