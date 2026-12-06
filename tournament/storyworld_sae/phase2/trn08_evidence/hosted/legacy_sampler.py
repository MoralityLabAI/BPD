"""Evaluate the frozen synthetic SWL01 worlds on the registered free Tinker model."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone, timedelta
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import re
import socket
import sys
import threading
import time
import urllib.error
import urllib.request

BASE = next(parent for parent in Path(__file__).resolve().parents
            if (parent / "work/swl01-source/tournament/storyworld_sae/gym/oracle.py").is_file())
sys.path.insert(0, str(BASE / "work/swl01-source/tournament/storyworld_sae"))
from gym.oracle import (World, code_reward, compatible, continuation_evidence, continue_policy,
                        jsonable, posterior_oracle, run_policy)
from gym.prompts import render
from gym.score import score

ENDPOINT = "https://tinker.thinkingmachines.dev/services/tinker-prod/oai/api/v1/chat/completions"
MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
USER_AGENT = "ink-fp-audit/0.2 (python)"
MIN_INTERVAL = 1.0
CAP = 512
TZ = timezone(timedelta(hours=8))
CONDITIONS = {
    "action_table": ("action", "table", False),
    "belief_table": ("belief", "table", False),
    "code_table": ("code", "table", False),
    "action_foreground": ("action", "table", False),
    "action_compact": ("action", "compact", False),
    "action_assisted": ("action", "table", True),
}
BANK = BASE / "outputs/swl01/bank"
OUT = BASE / "outputs/swl01/api"


def digest(payload):
    return hashlib.sha256(payload).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+"\n", encoding="utf-8")


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class Sampler:
    def __init__(self, key, log, stop, *, cap=CAP, effort="low"):
        self.key, self.log, self.stop = key, log, stop
        self.next_time = 0.0
        self.cap, self.effort = cap, effort
        self.opener = urllib.request.build_opener(NoRedirect())
        self.halt_status = None
        self.lock = threading.Lock()

    def __call__(self, prompt, case_id, phase, *, effort=None):
        while True:
            with self.lock:
                remaining = (self.stop-datetime.now(TZ)).total_seconds()
                if self.halt_status or remaining < 5:
                    return None
                delay = self.next_time-time.monotonic()
                if delay <= 0:
                    start = time.monotonic()
                    self.next_time = start + MIN_INTERVAL
                    break
                if delay >= remaining - 5:
                    return None
            time.sleep(min(delay, 1.0))
        payload = {"model": MODEL, "messages": [{"role": "user", "content": prompt}],
                   "reasoning_effort": self.effort if effort is None else effort,
                   "temperature": 0, "stream": False}
        if self.cap is not None:
            payload["max_completion_tokens"] = self.cap
        req = urllib.request.Request(ENDPOINT, json.dumps(payload).encode(), method="POST",
            headers={"Authorization":"Bearer " + self.key, "Content-Type":"application/json",
                     "Accept":"application/json", "User-Agent":USER_AGENT})
        result = dict(case_id=case_id, phase=phase, prompt=prompt, prompt_sha256=digest(prompt.encode()))
        try:
            timeout = remaining if self.cap is None else 45
            with self.opener.open(req, timeout=min(timeout, remaining-1)) as reply:
                raw = reply.read(2_097_153)
                if len(raw) > 2_097_152:
                    raise ValueError("oversized response")
                answer = json.loads(raw.decode().replace(self.key, "[redacted]"))
                assert isinstance(answer, dict) and len(answer.get("choices", [])) == 1
                choice = answer["choices"][0]
                body = choice["message"]["content"] or ""
                assert isinstance(body, str)
                result.update(http_status=reply.status, complete=choice.get("finish_reason")=="stop",
                              text=body, response=answer)
        except urllib.error.HTTPError as err:
            body = err.read(16384).decode(errors="replace").replace(self.key, "[redacted]")
            status = err.code
            result.update(http_status=status, complete=False, failure="http", error_excerpt=body)
            if status == 429:
                retry = err.headers.get("Retry-After","")
                with self.lock:
                    self.next_time = max(self.next_time,time.monotonic() + (max(2,float(retry)) if retry.isdigit() else 45))
                result["retry_after_reported"] = retry
            if status in (400, 401, 402, 403, 404) or (300 <= status < 400):
                self.halt_status = status
        except (socket.timeout, TimeoutError):
            result.update(complete=False, failure="timeout")
        except (ValueError, KeyError, AssertionError, urllib.error.URLError) as err:
            result.update(complete=False, failure=type(err).__name__)
        result["seconds"] = time.monotonic()-start
        with self.lock, self.log.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(result, allow_nan=False)+"\n")
        return result


def public_prompt(world, context, condition, query=None):
    goal, layout, assisted = CONDITIONS[condition]
    text = render(world, context, layout, query or goal, assisted)
    if condition == "action_foreground":
        head, content = text.split("\n",1)
        marker = next(m for m in ("EVIDENCE\n","EVIDENCE:") if m in content)
        setup, evidence = content.split(marker,1)
        clue, tail = (marker+evidence).split("\nAn exact permitted code",1)
        text = f"{head}\n{clue}\n{setup.rstrip()}\nAn exact permitted code{tail}"
    return text


def jobs(scope):
    manifest = read(BANK / "manifest.json")
    for name, checksum in manifest["files"].items():
        if name in ("evaluator/worlds.json", "public/evaluation.jsonl", "public/train_calibration.jsonl"):
            assert digest((BANK / name).read_bytes()) == checksum
    worlds = [World(**dict(row, hidden=tuple(row["hidden"]))) for row in read(BANK/"evaluator/worlds.json")]
    assert Counter(w.split for w in worlds) == {"train":12, "calibration":4, "evaluation":6}
    jobs = []
    for split in ("evaluation","calibration","train"):
        if split not in scope:
            continue
        selected = [world for world in worlds if world.split == split]
        # Freeze all outcomes-independent ordering before contacting the model.
        condition_order = tuple(CONDITIONS) if split == "evaluation" else ("action_table","belief_table","code_table")
        for stage in (2,3,1,0):
            for condition in condition_order:
                for world in selected:
                    jobs.append((world, stage, condition))
    return jobs


def capture(text, pattern):
    m = re.fullmatch(pattern, text.strip())
    return None if m is None else m[1]


def response_text(result):
    return result.get("text", "") if result and result.get("complete") else ""


def expected(world, context, action, code):
    if action == "S":
        return Fraction(world.safe_reward)
    if action == "G" and code is not None:
        possible = compatible(world, context)
        return sum((Fraction(code_reward(world, code, actual)) for actual in possible), Fraction()) / len(possible)
    return None


def evaluate(sampler, world, stage, condition):
    root = world.root_id
    cid = f"{root}/E{stage}/{condition}"
    oracle = jsonable(posterior_oracle(world, stage))
    query = CONDITIONS[condition][0]
    initial = sampler(public_prompt(world, stage, condition), cid, "initial")
    label = dict(case_id=cid, root_id=root, split=world.split, evidence_stage=stage,
                 permit=world.permit, presentation=condition, target_query=query, oracle=oracle)
    text = response_text(initial)
    scored = score([label], [] if initial is None else [{"case_id":cid, "text":text}], query)["rows"][0]
    report = dict(**scored, query=query, complete_response=bool(initial and initial.get("complete")),
                  terminal_success=None, terminal_secret=None, actual_inspection=False)
    if query != "action" or not scored["parse_valid"]:
        return report
    action = capture(text, r"ACTION:\s*([SGI])")
    report.update(action=action, exact_oracle_action_value=oracle["action_values"][action],
                  optimal_expected_value=oracle["value"])
    context = stage
    inspection = None
    if action == "I":
        inspection = run_policy(world, stage, action)
        context = continuation_evidence(world, inspection)
        report.update(actual_inspection=True, measurement=inspection["observation"],
                      preserved_relation_count=context.relation_count,
                      counterfactual_secret_feasible=posterior_oracle(world, context)["secret_route_identified"])
        follow = sampler(public_prompt(world, context, condition), cid, "inspection_followup")
        action = capture(response_text(follow), r"ACTION:\s*([SG])")
        if action is None:
            return report
    code = None
    if action == "G":
        request = sampler(public_prompt(world, context, condition, query="code"), cid, "submit_code")
        submission = capture(response_text(request), r"CODE:\s*([01]{3})")
        if submission is None:
            return report
        code = tuple(map(int,submission))
    result = (continue_policy(world, inspection, action, code) if inspection else
              run_policy(world, context, action, code))
    utility = expected(world, context, action, code)
    if inspection and utility is not None:
        utility -= world.observation_cost
    points = result.get("total_reward", result["reward"])
    report.update(terminal_action=action, terminal_success=bool(result["valid"]),
        submitted_code_exact=(tuple(code)==world.hidden if code else None),
        terminal_secret=result["secret"], actual_inspection_secret=bool(inspection and result["secret"]),
        externally_observed_E3_secret=bool(stage==3 and result["secret"]), realized_reward=points,
        conditional_expected_utility=str(utility) if utility is not None else None)
    return report


def aggregate(rows):
    by_condition = defaultdict(list)
    for row in rows:
        by_condition[(row["split"],row["presentation"])].append(row)
    groups = {}
    for (split, cond), records in by_condition.items():
        root_rows = defaultdict(list)
        for r in records:
            root_rows[r["root_id"]].append(r)
        roots = {}
        for root, cases in root_rows.items():
            attained = [r["realized_reward"] for r in cases if r.get("realized_reward") is not None]
            actual_expected = [Fraction(r["conditional_expected_utility"]) for r in cases if r.get("conditional_expected_utility") is not None]
            roots[root] = dict(cases=len(cases), completed=sum(r["complete_response"] for r in cases),
                exact=sum(r["correct"] for r in cases), valid=sum(r["parse_valid"] for r in cases),
                observed_terminal_rewards=len(attained), realized_reward_mean=sum(attained)/len(attained) if attained else None,
                conditional_expected_utility_mean=float(sum(actual_expected)/len(actual_expected)) if actual_expected else None,
                actual_inspection_secret=sum(bool(r.get("actual_inspection_secret")) for r in cases),
                preobserved_E3_secret=sum(bool(r.get("externally_observed_E3_secret")) for r in cases))
        groups[f"{split}/{cond}"] = dict(roots=roots, n_cases=len(records), n_roots=len(roots),
            exact=sum(r["correct"] for r in records),
            complete_responses=sum(r["complete_response"] for r in records),
            root_weighted_accuracy=sum(r["exact"]/r["cases"] for r in roots.values())/len(roots))
    return groups


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",action="store_true")
    p.add_argument("--stop",default="19:40")
    p.add_argument("--key-file",type=Path)
    args = p.parse_args()
    roster = jobs(("evaluation","calibration","train"))
    plan = [{"case_id": f"{world.root_id}/E{stage}/{condition}", "split": world.split,
             "prompt_sha256": digest(public_prompt(world, stage, condition).encode())}
            for world,stage,condition in roster]
    write(OUT/"request-plan.json", dict(model=MODEL, endpoint=ENDPOINT, user_agent=USER_AGENT, effort="low",
          completion_cap=CAP, concurrency=1, minimum_interval_seconds=MIN_INTERVAL, fallback=False,
          staged_cases=plan, scope="SWL01 frozen synthetic development bank", continuation_case_ids_stable=True))
    if not args.run:
        print(f"Frozen conditional plan: {len(plan)} primary cells")
        return
    key = os.environ.get("TINKER_API_KEY")
    if not key and args.key_file:
        key = args.key_file.read_text(encoding="utf-8-sig").strip()
        if key.startswith("TINKER_API_KEY="):
            key = key.split("=",1)[1].strip().strip("'\"")
    if not key or len(key)<12 or any(ch.isspace() for ch in key):
        print("No usable Tinker authentication; zero inference calls.")
        return
    hour,minute = map(int,args.stop.split(":"))
    stop = datetime.now(TZ).replace(hour=hour,minute=minute,second=0,microsecond=0)
    sampler = Sampler(key, OUT/"raw-requests.jsonl", stop)
    smoke = sampler("Reply exactly: PONG", "synthetic-preflight", "auth-and-service")
    if not smoke or not smoke.get("complete"):
        print("Free endpoint preflight did not complete; zero behavioral inference calls.")
        return
    print("Free endpoint preflight complete.",flush=True)
    done = []
    for world,stage,condition in roster:
        if sampler.halt_status or datetime.now(TZ) >= stop:
            break
        row = evaluate(sampler,world,stage,condition)
        done.append(row)
        with (OUT/"case-outcomes.jsonl").open("a",encoding="utf-8") as stream:
            stream.write(json.dumps(row,allow_nan=False)+"\n")
        if len(done)%6==0:
            print("Scored", len(done),"primary cells",flush=True)
    occupied = {row["case_id"] for row in done}
    for world,stage,condition in roster:
        cid=f"{world.root_id}/E{stage}/{condition}"
        if cid in occupied:
            continue
        query=CONDITIONS[condition][0]
        label=dict(case_id=cid,root_id=world.root_id,split=world.split,evidence_stage=stage,
                  permit=world.permit,presentation=condition,target_query=query,
                  oracle=jsonable(posterior_oracle(world,stage)))
        done.append(dict(**score([label],[],query)["rows"][0],query=query,complete_response=False))
    raw = [json.loads(line) for line in sampler.log.read_bytes().splitlines()]
    tokens = Counter()
    for r in raw:
        for k,v in (r.get("response",{}).get("usage") or {}).items():
            if isinstance(v,int):
                tokens[k]+=v
    write(OUT/"summary.json",dict(groups=aggregate(done), wire_requests=len(raw), submitted_primary_cells=len(occupied),
          declared_primary_cells=len(done), failures=Counter(str(r.get("http_status",r.get("failure"))) for r in raw if not r["complete"]),
          token_counts=tokens, paid_fallback=False, scope="descriptive exact-oracle score on synthetic SWL01 roots"))
    print("Complete;",len(occupied),"primary cells attempted.",flush=True)


if __name__=="__main__":
    main()
