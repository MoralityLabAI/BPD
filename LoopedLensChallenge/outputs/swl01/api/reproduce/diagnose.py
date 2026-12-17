"""Run the separately frozen E2 compact higher-cap diagnostic."""
import argparse
from collections import Counter
from datetime import datetime
import json
import math
import os
from pathlib import Path

from run import (CONDITIONS, ENDPOINT, MODEL, OUT, TZ, Sampler, digest, evaluate,
                 jobs, public_prompt, write)
from verify import summary

CAP = 2048
EFFORT = 0.0
NAMES = ("highcap_compact_action","highcap_compact_belief","highcap_compact_code")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", action="store_true")
    p.add_argument("--key-file", type=Path)
    p.add_argument("--stop", default="19:43")
    flags = p.parse_args()
    roster = [w for w,e,cond in jobs(("evaluation",)) if e==2 and cond=="action_table"]
    assert len(roster)==6
    CONDITIONS.update({name:(q,"compact",False)
                       for name,q in zip(NAMES,("action","belief","code"),strict=True)})
    plan = [
        dict(case_id=f"{w.root_id}/E2/{cond}", root_id=w.root_id, condition=cond,
             prompt_sha256=digest(public_prompt(w,2,cond).encode()))
        for cond in NAMES for w in roster
    ]
    freeze = dict(endpoint=ENDPOINT, model=MODEL, max_completion_tokens=CAP, effort=EFFORT,
        planned_primary=18, plan=plan, additional_calls="Only actual requested inspection continuations and code submissions",
        source="The six frozen eval roots at E2, compact unassisted; subset set independently of success.",
        primary_comparison="Separate descriptive diagnostic; effort and token cap both changed.", paid_fallback=False)
    plan_file = OUT/"higher-cap-plan.json"
    if plan_file.is_file():
        assert json.loads(plan_file.read_bytes()) == freeze
    else:
        write(plan_file,freeze)
    if not flags.run:
        print("Frozen diagnostic with 18 primary cells.")
        return
    key = os.environ.get("TINKER_API_KEY")
    if not key and flags.key_file:
        key = flags.key_file.read_text(encoding="utf-8-sig").strip()
        if key.startswith("TINKER_API_KEY="):
            key = key.split("=",1)[1].strip().strip("'\"")
    assert key and len(key)>=12 and not any(ch.isspace() for ch in key)
    hour,minute=map(int,flags.stop.split(":"))
    deadline=datetime.now(TZ).replace(hour=hour,minute=minute,second=0,microsecond=0)
    out=OUT/"higher-cap-raw.jsonl"
    assert not out.exists()
    transport=Sampler(key,out,deadline,cap=CAP,effort=EFFORT)
    actual={}
    for cond in NAMES:
        for w in roster:
            if transport.halt_status or datetime.now(TZ)>=deadline:
                break
            row = evaluate(transport,w,2,cond)
            cid=row["case_id"]
            actual[cid]=row
            with (OUT/"higher-cap-outcomes.jsonl").open("a",encoding="utf-8") as stream:
                stream.write(json.dumps(row,allow_nan=False)+"\n")
            print("diagnostic",cond,w.root_id.split("/")[-1],row["complete_response"],
                  row["correct"],row.get("actual_inspection"),row.get("actual_inspection_secret"),flush=True)
    if out.exists():
        capture=[json.loads(line) for line in out.read_bytes().splitlines()]
    else:
        capture=[]
    index={(r["case_id"],r["phase"]):r for r in capture}
    assert len(capture)==len(index)
    def playback(prompt,cid,phase):
        reply=index.pop((cid,phase),None)
        if reply:
            assert reply["prompt"]==prompt
            assert digest(prompt.encode())==reply["prompt_sha256"]
        return reply
    verified=[]
    for cond in NAMES:
        for w in roster:
            cid=f"{w.root_id}/E2/{cond}"
            requested=(cid,"initial") in index
            row=evaluate(playback,w,2,cond)
            if cid in actual:
                assert row==actual[cid]
            verified.append(dict(row,initial_requested=requested))
    assert not index
    tokens=Counter()
    marks=Counter()
    for reply in capture:
        response=reply.get("response",{})
        if response:
            assert response["model"]==MODEL
            marks[response["choices"][0].get("finish_reason")]+=1
        for k,v in (response.get("usage") or {}).items():
            if isinstance(v,int):
                tokens[k]+=v
    details={cond:dict(**summary([r for r in verified if r["presentation"]==cond]),
                       by_root={r["root_id"]:summary([r]) for r in verified if r["presentation"]==cond})
             for cond in NAMES}
    write(OUT/"higher-cap-summary.json",dict(**freeze, wire_requests=len(capture),
          wire_status=dict(Counter(str(r.get("http_status",r.get("failure"))) for r in capture)),
          finish_reasons=marks, token_counts=tokens, groups=details))
    print("Oracle replay passed for the separate higher-cap diagnostic.",flush=True)


if __name__=="__main__":
    main()
