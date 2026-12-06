"""Private, review-only Codex JSONL candidate extraction."""
import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

TOPIC = re.compile(r'\b(?:mechinterp|bpd|loopscope|trm|ldt|evalmath|activation patch|causal intervention|dark.fiber|nanbeige|mechanistic interpretability|recurrent state|3050)\b', re.I)
PROTECTED = re.compile(r'ARG[-_ ]?03[-_ ]?N|(?:sealed|protected).{0,35}(?:test|confirm|cohort|root)|--phase\s+confirmation|confirmation.{0,35}(?:sealed|protected)|test\.jsonl|release.manifest', re.I)
SECRET = re.compile(r'\b(?:sk-[a-z0-9_-]{12,}|gh[pousr]_[a-z0-9_]{12,}|github_pat_[a-z0-9_]{12,}|hf_[a-z0-9]{12,}|AKIA[A-Z0-9]{16})\b|-----BEGIN [A-Z ]*PRIVATE KEY-----|(?:api[_ -]?key|access[_ -]?token|authorization|password|secret)\s*["\x27]?\s*[:=]\s*["\x27]?\S+', re.I)
HOME = re.compile(r'(?:[A-Z]:[\\/](?:Users|Documents and Settings)[\\/][^\\/\s"\x27]+|/(?:home|Users|mnt/[a-z]/Users)/[^/\s"\x27]+)', re.I)

def visible(e):
    if not isinstance(e,dict) or e.get("type")!="response_item":
        return None
    p=e.get("payload")
    if not isinstance(p,dict) or p.get("channel") in ("analysis","reasoning"):
        return None
    k=p.get("type")
    if k=="message" and p.get("role") in ("user","assistant"):
        c=p.get("content")
        if not isinstance(c,list):
            return None
        return {"kind":p["role"],"text":"\n".join(str(x.get("text","")) for x in c if isinstance(x,dict) and x.get("type") in ("input_text","output_text","text"))}
    if k in ("function_call","custom_tool_call"):
        return {"kind":"call","call_id":str(p.get("call_id") or ""),"tool":str(p.get("name") or ""),"text":str(p.get("arguments",p.get("input","")))}
    if k in ("function_call_output","custom_tool_call_output"):
        return {"kind":"result","call_id":str(p.get("call_id") or ""),"text":str(p.get("output",""))}
    return None

def process(path, machine, counts):
    sha=hashlib.sha256()
    relevant=False
    blocked=set()
    items=[]
    pending={}
    for n,raw in enumerate(path.open("rb"),1):
        sha.update(raw)
        try:
            item=visible(json.loads(raw))
        except (ValueError,UnicodeError):
            counts["malformed_lines"]+=1
            continue
        if item is None:
            counts["ignored_events"]+=1
            continue
        t=item["text"]
        relevant |= bool(TOPIC.search(t))
        if PROTECTED.search(t):
            blocked.add("protected_signal")
        if SECRET.search(t):
            blocked.add("credential_signal")
        item.update(text=HOME.sub("<HOME>",t)[:12000],line=n,truncated=len(t)>12000)
        k=item["kind"]
        if k=="call":
            cid=item["call_id"]
            if not cid or cid in pending:
                counts["unmatched_calls"]+=1
            else:
                pending[cid]=item
            continue
        if k=="result":
            call=pending.pop(item["call_id"],None)
            if not call:
                counts["unmatched_results"]+=1
                continue
            item={"kind":"tool_pair","call":call,"result":item}
        items.append(item)
    counts["files_seen"]+=1
    counts["unmatched_calls"]+=len(pending)
    sid=sha.hexdigest()
    if blocked:
        counts["quarantined_files"]+=1
        for reason in blocked:
            counts[reason]+=1
        return sid,[]
    if not relevant:
        counts["off_topic_files"]+=1
        return sid,[]
    counts["topic_files"]+=1
    return sid,[{"schema":"mgo.event.v1","machine":machine,"session_sha256":sid,"group_id":sid,"sequence":i,"event":e,"family":None,"split":"review_pool","training_admission":False,"evidence_status":"unverified_log"} for i,e in enumerate(items)]

def run(sources,machine,out):
    out=Path(out).expanduser()
    out.mkdir(parents=True,exist_ok=False)
    counts=Counter()
    seen=set()
    with (out/"review_events.jsonl").open("w",encoding="utf-8") as f:
        for src in sources:
            p=Path(src).expanduser()
            if not p.exists():
                counts["missing_sources"]+=1
                continue
            for path in ([p] if p.is_file() else p.rglob("*.jsonl")):
                if path.suffix!=".jsonl" or path.is_symlink() or not path.is_file() or out.resolve() in path.resolve().parents:
                    continue
                # Do not read known protected data or unrelated benchmark JSONL.
                if "test.jsonl"==path.name or PROTECTED.search(str(path)):
                    counts["skipped_protected_path"]+=1
                    continue
                if p.is_dir() and not path.name.startswith("rollout-"):
                    counts["skipped_unrecognized_filename"]+=1
                    continue
                sid,rows=process(path,machine,counts)
                if sid in seen:
                    counts["duplicate_files"]+=1
                    continue
                seen.add(sid)
                for row in rows:
                    f.write(json.dumps(row,ensure_ascii=False)+"\n")
                    counts["review_events"]+=1
                    counts[row["event"]["kind"]]+=1
    receipt={"machine":machine,"counts":dict(counts),"unique_files":len(seen),"training_admitted":0,"private_review_required":True}
    (out/"receipt.json").write_text(json.dumps(receipt,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(receipt))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--source",action="append",required=True)
    p.add_argument("--machine",choices=["rtx3050","local","other"],required=True)
    p.add_argument("--out",required=True)
    a=p.parse_args()
    run(a.source,a.machine,a.out)
