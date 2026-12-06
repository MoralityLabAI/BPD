"""Private, review-only Codex JSONL candidate extraction."""
import argparse
import hashlib
import gzip
import io
from itertools import groupby
import json
import re
from collections import Counter
from pathlib import Path

TOPIC = re.compile(r'\b(?:mechinterp|bpd|loopscope|trm|ldt|evalmath|activation (?:patch|steer|intervention)|causal intervention|param(?:eter)?[-_ ]decomp(?:osition)?|mechanistic geometry|inkling|low[-_ ]vram|collatz|amm[-_ ]?[0-9]+|blc[-_ ]?[0-9]+|dark.fiber|nanbeige|mechanistic interpretability|recurrent state|3050)\b', re.I)
PROTECTED = re.compile(r'ARG[-_ ]?03[-_ ]?N|(?:sealed|protected).{0,35}(?:test|confirm|cohort|root)|--phase\s+confirmation|confirmation.{0,35}(?:sealed|protected)|(?<![\w.-])test\.jsonl|release.manifest|(?:^|[\\/])(?:confirmation|sealed[_-](?:eval|test)|protected[_-](?:eval|test))[\\/]|["\x27](?:split|phase|partition)["\x27]\s*:\s*["\x27]confirmation["\x27]', re.I)
SECRET = re.compile(r'\b(?:sk-[a-z0-9_-]{12,}|gh[pousr]_[a-z0-9_]{12,}|github_pat_[a-z0-9_]{12,}|hf_[a-z0-9]{12,}|AKIA[A-Z0-9]{16})\b|-----BEGIN [A-Z ]*PRIVATE KEY-----|(?:api[_ -]?key|access[_ -]?token|authorization|password|secret)\s*["\x27]?\s*[:=]\s*["\x27]?\S+', re.I)
HOME = re.compile(r'(?:[A-Z]:[\\/]+(?:Users|Documents and Settings)[\\/]+[^\\/\s"\x27]+|/(?:home|Users|mnt/[a-z]/Users)/[^/\s"\x27]+)', re.I)

def is_approval_metadata(text):
    if not text.lstrip().startswith("{") or '"user_authorization"' not in text:
        return False
    try:
        value = json.loads(text)
    except ValueError:
        return False
    return (
        isinstance(value, dict)
        and value.keys() == {"outcome", "rationale", "risk_level", "user_authorization"}
        and value["outcome"] in ("allow", "deny")
        and value["user_authorization"] in ("high", "medium", "low", "none", "unknown")
    )


def visible(e):
    if not isinstance(e,dict) or e.get("type")!="response_item":
        return None
    p=e.get("payload")
    if not isinstance(p,dict) or any(p.get(field) in ("analysis", "reasoning") for field in ("channel", "phase")):
        return None
    k=p.get("type")
    if k=="message" and p.get("role") in ("user","assistant"):
        c=p.get("content")
        if not isinstance(c,list):
            return None
        text = "\n".join(str(x.get("text", "")) for x in c if isinstance(x, dict)
                         and x.get("type") in ("input_text", "output_text", "text"))
        if (p["role"] == "assistant" and is_approval_metadata(text)) or text.lstrip().startswith(
            "<codex_internal_context"
        ):
            return None
        return {"kind": p["role"], "text": text}
    if k in ("function_call","custom_tool_call"):
        return {"kind":"call","call_id":str(p.get("call_id") or ""),"tool":".".join(str(p[field]) for field in ("namespace", "name") if p.get(field)),"text":str(p.get("arguments",p.get("input","")))}
    if k in ("function_call_output","custom_tool_call_output"):
        return {"kind":"result","call_id":str(p.get("call_id") or ""),"text":str(p.get("output",""))}
    return None

def local_records(path):
    if path.name.endswith(".jsonl.zst"):
        # Python 3.12 hosts use the optional CPU-only zstandard package.
        import zstandard

        reader = io.BufferedReader(zstandard.open(path, "rb"))
    else:
        reader = path.open("rb")
    with reader as stream:
        for line, raw in enumerate(stream, 1):
            yield line, raw, None


def archive_sessions(path):
    """Yield groups of normalized records from the pinned archive's event stream.

    Invalid envelopes cannot be safely assigned to a session. Fail the import
    so a truncated group cannot silently bypass session-level quarantine.
    """
    with gzip.open(path, "rb") as stream:
        def records():
            for archive_line, raw in enumerate(stream, 1):
                entry = json.loads(raw)
                sid = entry["session_id"]
                line = entry["source_line"]
                payload = entry["payload"]
                if (not isinstance(sid, str) or not sid or type(line) is not int
                        or line < 1 or not isinstance(payload, dict)
                        or not isinstance(entry["event_type"], str)
                        or payload.get("type") != entry["event_type"]):
                    raise ValueError(f"invalid archive envelope at line {archive_line}")
                yield sid, line, raw, {"type": "response_item", "payload": payload}

        seen = set()
        for sid, group in groupby(records(), key=lambda record: record[0]):
            if sid in seen:
                raise ValueError("archive session appears in multiple groups")
            seen.add(sid)

            def session_records():
                previous = 0
                for _, line, raw, event in group:
                    if line <= previous:
                        raise ValueError("archive source lines must be increasing")
                    previous = line
                    yield line, raw, event

            yield sid, session_records()


def strip_user_context(text):
    """Remove recorded workspace scaffolding, retaining the actual user request."""
    if text.lstrip().startswith("# AGENTS.md instructions"):
        _, marker, request = text.partition("</environment_context>")
        if marker:
            return request.lstrip()
    if text.lstrip().startswith("<environment_context>"):
        _, marker, request = text.partition("</environment_context>")
        if marker:
            return request.lstrip()
    return text


def inspect_records(records, counts, *, retain_unpaired=False):
    sha=hashlib.sha256()
    relevant=False
    blocked=set()
    items=[]
    pending={}
    observed = hashlib.sha256()
    visible_events = 0
    for n, raw, normalized in records:
        sha.update(raw)
        try:
            item=visible(normalized if normalized is not None else json.loads(raw))
        except (ValueError,UnicodeError):
            counts["malformed_lines"]+=1
            continue
        if item is None:
            counts["ignored_events"]+=1
            continue
        counts["visible_" + item["kind"]] += 1
        visible_events += 1
        canonical = [item["kind"], item.get("tool"), item.get("call_id"), item["text"]]
        observed.update(json.dumps(canonical, ensure_ascii=True).encode() + b"\n")
        t=item["text"]
        relevant = relevant or bool(TOPIC.search(t))
        if "protected_signal" not in blocked and PROTECTED.search(t):
            blocked.add("protected_signal")
        if "credential_signal" not in blocked and SECRET.search(t):
            blocked.add("credential_signal")
        if blocked:
            # Preserve counts and the observable fingerprint, but stop storing payloads.
            item.pop("text")
            items.clear()
        else:
            if item["kind"] == "user":
                t = strip_user_context(t)
            item.update(text=HOME.sub("<HOME>", t[:12000]), line=n, truncated=len(t) > 12000)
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
        if not blocked:
            items.append(item)
    counts["files_seen"]+=1
    counts["unmatched_calls"]+=len(pending)
    if blocked:
        counts["quarantined_files"]+=1
        for reason in blocked:
            counts[reason]+=1
    elif not relevant:
        counts["off_topic_files"]+=1
    else:
        counts["topic_files"]+=1
    if retain_unpaired and pending and not blocked:
        items.extend(dict(item, kind="unpaired_call") for item in pending.values())
        items.sort(key=lambda item: item["result"]["line"] if item["kind"] == "tool_pair" else item["line"])
    return {
        "sha256": sha.hexdigest(),
        "observable_sha256": observed.hexdigest(),
        "visible_events": visible_events,
        "quarantine": sorted(blocked),
        "relevant": relevant,
        "items": [] if blocked or not relevant else items,
    }


def process(path, machine, counts):
    inspected = inspect_records(local_records(path), counts)
    sid = inspected["sha256"]
    return sid,[{"schema":"mgo.event.v1","machine":machine,"session_sha256":sid,"group_id":sid,"sequence":i,"event":e,"family":None,"split":"review_pool","training_admission":False,"evidence_status":"unverified_log"} for i,e in enumerate(inspected["items"])]


def protected_path(path, source):
    relative = path.relative_to(source) if source.is_dir() else Path(path.name)
    return path.name == "test.jsonl" or any(PROTECTED.search(part) for part in relative.parts)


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
            for path in ([p] if p.is_file() else sorted(p.rglob("*.jsonl*"))):
                if not path.name.endswith((".jsonl", ".jsonl.zst")) or path.is_symlink() or not path.is_file() or out.resolve() in path.resolve().parents:
                    continue
                # Do not read known protected data or unrelated benchmark JSONL.
                if protected_path(path, p):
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
