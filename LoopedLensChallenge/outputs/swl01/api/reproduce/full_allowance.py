"""Replay only the frozen length-limited evaluation cells with the provider context allowance."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from functools import partial
from datetime import datetime
import json
import os
from pathlib import Path

from run import (CONDITIONS, ENDPOINT, MODEL, OUT, TZ, Sampler, digest, evaluate,
                 jobs, public_prompt, write)
from verify import summary, rows


def freeze():
    primary_file = OUT/"raw-requests.jsonl"
    diagnostic_file = OUT/"higher-cap-raw.jsonl"
    sources = [(diagnostic_file, 0.0), (primary_file, "low")]
    roster={(w.root_id,e,c):(w,e,c) for w,e,c in jobs(("evaluation",))}
    conditions=("highcap_compact_action","highcap_compact_belief","highcap_compact_code")
    CONDITIONS.update({name:(q,"compact",False)
        for name,q in zip(conditions,("action","belief","code"),strict=True)})
    worlds={w.root_id:w for w,_,_ in roster.values()}
    selected=[]
    for path,effort in sources:
        for row in rows(path):
            if row["phase"]!="initial" or "/evaluation/" not in row["case_id"]:
                continue
            choice=(row.get("response",{}).get("choices") or [{}])[0]
            if choice.get("finish_reason")!="length":
                continue
            root,tag,cond=row["case_id"].rsplit("/",2)
            stage=int(tag[1:])
            world=worlds[root]
            prompt=public_prompt(world,stage,cond)
            assert row["prompt"]==prompt and row["prompt_sha256"]==digest(prompt.encode())
            selected.append((world,stage,cond,effort,row))
    assert len(selected)==98
    assert [r[-1]["case_id"].split("/")[-3] for r in selected[:2]]==["0003","0005"]
    assert all(r[3]==0.0 and r[2]=="highcap_compact_code" for r in selected[:2])
    assert all(r[3]=="low" for r in selected[2:])
    plan = dict(endpoint=ENDPOINT, model=MODEL, host_free_context_tokens=65536,
        budget_field_omitted="max_completion_tokens",
        documented_default="When unset, generation can run to the end of the model's context.",
        pricing_source="https://thinkingmachines.ai/tinker/pricing/",
        endpoint_default_source="https://tinker-docs.thinkingmachines.ai/inference/openai/chat-completions/",
        original_files_sha256={path.name:digest(path.read_bytes()) for path,_ in sources},
        isolated_lane=True, temperature=0, fallback=False, predeclared_order=[
            dict(case_id=row["case_id"], prompt_sha256=row["prompt_sha256"], original_finish_reason="length",
                 effort=effort, original_prompt_tokens=row["response"]["usage"]["prompt_tokens"],
                 context_remainder_tokens=65536-row["response"]["usage"]["prompt_tokens"])
            for _,_,_,effort,row in selected],
        continued_policy="Normal oracle observation continuations only when requested; no new evidence.")
    required=OUT/"full-allowance-plan.json"
    if required.exists():
        assert json.loads(required.read_bytes())==plan
    else:
        write(required,plan)
    (OUT/"full-allowance-plan.sha256").write_text(digest(required.read_bytes())+"\n",encoding="ascii")
    return selected,plan


def offline(selected, plan):
    path=OUT/"full-allowance-wire.jsonl"
    replies=rows(path) if path.exists() else []
    index={(r["case_id"],r["phase"]):r for r in replies}
    assert len(index)==len(replies)
    def playback(prompt,cid,phase):
        r=index.pop((cid,phase),None)
        if r:
            assert r["prompt"]==prompt and digest(prompt.encode())==r["prompt_sha256"]
        return r
    observed=[]
    for world,stage,cond,effort,prior in selected:
        cid=prior["case_id"]
        requested=(cid,"initial") in index
        outcome=evaluate(playback,world,stage,cond)
        observed.append(dict(outcome,initial_requested=requested,effort=effort))
    assert not index
    freeze_path=OUT/"full-allowance-plan.json"
    tokens=Counter()
    statuses=Counter()
    finishes=Counter()
    for r in replies:
        statuses[str(r.get("http_status",r.get("failure")))]+=1
        response=r.get("response")
        if response:
            assert response["model"]==MODEL
            finishes[response["choices"][0]["finish_reason"]]+=1
            for k,v in (response.get("usage") or {}).items():
                if isinstance(v,int):
                    tokens[k]+=v
    groups=defaultdict(list)
    for row in observed:
        groups[str(row["effort"])].append(row)
    result=dict(
        plan_sha256=digest(freeze_path.read_bytes()), recorded_wire_requests=len(replies),
        budget_field_omitted=plan["budget_field_omitted"], documented_context_tokens=65536,
        model=MODEL, wire_status=statuses, wire_finishes=finishes, token_counts=tokens,
        comparison="Selective retries of all earlier length-limited cells; separate from original panels.",
        by_effort={effort:summary(group) for effort,group in groups.items()},
        rows=observed)
    write(OUT/"full-allowance-summary.json",result)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",action="store_true")
    p.add_argument("--key-file",type=Path)
    p.add_argument("--stop",default="19:49")
    args=p.parse_args()
    selected,plan=freeze()
    checksum=digest((OUT/"full-allowance-plan.json").read_bytes())
    print("Frozen",len(selected),"replays; SHA-256",checksum,flush=True)
    if not args.run:
        return
    key=os.environ.get("TINKER_API_KEY")
    if not key and args.key_file:
        key=args.key_file.read_text(encoding="utf-8-sig").strip()
        if key.startswith("TINKER_API_KEY="):
            key=key.split("=",1)[1].strip().strip("'\"")
    assert key and len(key)>=12 and not any(ch.isspace() for ch in key)
    h,m=map(int,args.stop.split(":"))
    timer=datetime.now(TZ).replace(hour=h,minute=m,second=0,microsecond=0)
    ledger=OUT/"full-allowance-wire.jsonl"
    assert not ledger.exists()
    sampler=Sampler(key,ledger,timer,cap=None)
    def perform(entry):
        world,stage,cond,effort,prior=entry
        return evaluate(partial(sampler,effort=effort),world,stage,cond)

    with ThreadPoolExecutor(max_workers=3) as pool:
        pending = set()
        sequence = iter(selected)
        for _ in range(3):
            pending.add(pool.submit(perform,next(sequence)))
        while pending:
            finished,pending=wait(pending,return_when=FIRST_COMPLETED)
            for future in finished:
                outcome=future.result()
                with (OUT/"full-allowance-outcomes.jsonl").open("a",encoding="utf-8") as stream:
                    stream.write(json.dumps(outcome,allow_nan=False)+"\n")
                audit=offline(selected,plan)
                print(outcome["case_id"],outcome["complete_response"],outcome["correct"],
                      dict(audit["wire_finishes"]),audit["token_counts"].get("completion_tokens"),flush=True)
                entry=next(sequence,None)
                if entry and not sampler.halt_status and datetime.now(TZ)<timer:
                    pending.add(pool.submit(perform,entry))
    offline(selected,plan)


if __name__=="__main__":
    main()
