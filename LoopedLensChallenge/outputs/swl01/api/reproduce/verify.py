"""Replay oracle decisions from the recorded Tinker wire responses without sending any requests."""
from collections import Counter, defaultdict
from fractions import Fraction
import json
from pathlib import Path

from run import (BASE, BANK, CONDITIONS, ENDPOINT, MODEL, OUT, USER_AGENT, aggregate, digest,
                 evaluate, jobs, public_prompt, read, write)


def rows(path):
    raw = path.read_bytes()
    data = raw.splitlines()
    if data and not raw.endswith(b"\n"):
        data.pop()
    return [json.loads(line) for line in data]


def summary(lane):
    total = len(lane)
    filled = [r for r in lane if r.get("complete_response")]
    legal = [r for r in lane if r.get("parse_valid")]
    reward = [r for r in lane if "realized_reward" in r]
    code = [r for r in reward if r.get("submitted_code_exact") is not None]

    def average(items):
        return float(sum(items) / len(items)) if items else None

    return dict(planned=total, requested=sum(r["initial_requested"] for r in lane),
                completed=len(filled), legal=len(legal), exact=sum(r.get("correct",False) for r in lane),
                exact_per_planned=sum(r.get("correct",False) for r in lane)/total if total else None,
                exact_per_complete=(sum(r.get("correct",False) for r in filled)/len(filled) if filled else None),
                initial_actions=dict(Counter(r["action"] for r in legal if "action" in r)),
                actual_inspections=sum(bool(r.get("actual_inspection")) for r in lane),
                terminal_executions=len(reward), terminal_code_attempts=len(code),
                submitted_actual_code_exact=sum(r["submitted_code_exact"] for r in code),
                realized_reward_mean=average([Fraction(r["realized_reward"]) for r in reward]),
                initial_expected_utility_mean=average([Fraction(r["exact_oracle_action_value"])
                                                        for r in legal if "exact_oracle_action_value" in r]),
                conditional_policy_utility_mean=average([Fraction(r["conditional_expected_utility"])
                                                        for r in reward if r.get("conditional_expected_utility") is not None]),
                actual_inspection_secret_ending=sum(bool(r.get("actual_inspection_secret")) for r in lane),
                preobserved_E3_secret_ending=sum(bool(r.get("externally_observed_E3_secret")) for r in lane),
                oracle_feasible_postinspection_secret=sum(bool(r.get("counterfactual_secret_feasible")) for r in lane))


def report():
    plan_file = OUT/"request-plan.json"
    raw_file = OUT/"raw-requests.jsonl"
    outcomes_file = OUT/"case-outcomes.jsonl"
    outcomes = rows(outcomes_file)
    raw = rows(raw_file)
    plan = read(plan_file)
    planned = jobs(("evaluation","calibration","train"))
    assert plan["model"] == MODEL and plan["endpoint"] == ENDPOINT and plan["fallback"] is False
    index = {(r["case_id"],r["phase"]):r for r in raw}
    assert len(index)==len(raw)
    total_usage = Counter()
    truncated = Counter()
    for r in raw:
        assert digest(r["prompt"].encode()) == r["prompt_sha256"]
        if "response" not in r:
            continue
        assert r["http_status"] == 200 and r["response"]["model"] == MODEL
        response = r["response"]
        choice = response["choices"][0]
        assert choice["finish_reason"] == "stop" if r["complete"] else choice["finish_reason"] != "stop"
        assert r["text"] == (choice["message"]["content"] or "")
        if choice["finish_reason"] != "stop":
            truncated[str(choice["finish_reason"])] += 1
        for key,value in (response.get("usage") or {}).items():
            if isinstance(value,int):
                total_usage[key] += value
    initial = index.pop(("synthetic-preflight","auth-and-service"))
    assert initial["complete"] and initial["text"].strip() == "PONG"
    pre = dict(endpoint=ENDPOINT, model=MODEL, user_agent=USER_AGENT, http_status=initial["http_status"],
               recorded_response_model=initial["response"]["model"], response_exact=True,
               official_free_pricing_source="https://tinker-docs.thinkingmachines.ai/changelog/",
               official_api_source="https://tinker-docs.thinkingmachines.ai/inference/openai/overview/",
               paid_fallback=False)
    write(OUT/"endpoint-receipt.json",pre)
    expected_replay = {}

    def replay(prompt, cid, phase):
        row = index.pop((cid,phase),None)
        if row:
            assert row["prompt"] == prompt, (cid,phase)
        return row

    for (world,stage,condition), config in zip(planned,plan["staged_cases"],strict=True):
        cid = f"{world.root_id}/E{stage}/{condition}"
        assert cid == config["case_id"]
        assert digest(public_prompt(world,stage,condition).encode())==config["prompt_sha256"]
        sent = (cid,"initial") in index
        result = evaluate(replay,world,stage,condition)
        expected_replay[cid] = dict(result,initial_requested=sent)
    assert not index, list(index)[:3]
    for row in outcomes:
        reference = expected_replay[row["case_id"]]
        assert dict(row,initial_requested=reference["initial_requested"]) == reference
    groups=defaultdict(list)
    for row in expected_replay.values():
        groups[row["split"],row["presentation"]].append(row)
    group_summary={}
    for (split,condition),cases in sorted(groups.items()):
        root_groups = defaultdict(list)
        for case in cases:
            root_groups[case["root_id"]].append(case)
        group_summary[f"{split}/{condition}"] = dict(**summary(cases),
            by_root={root:summary(data) for root,data in root_groups.items()},
            by_stage={f"E{i}":summary([r for r in cases if r["evidence_stage"]==i]) for i in range(4)})
    verdict = dict(snapshot_covers_saved_rows=len(outcomes), wire_requests=len(raw),
        planned_primary_cases=len(expected_replay), stages=list(CONDITIONS), 
        endpoint_status=dict(Counter(str(row.get("http_status",row.get("failure"))) for row in raw)),
        transport_failures=dict(Counter(str(row.get("failure")) for row in raw if row.get("failure"))),
        non_stop_finish_reasons=dict(truncated), token_counts=dict(total_usage),
        evaluator_source_sha256={p.name:digest(p.read_bytes()) for p in
             sorted((BASE/"work/swl01-source/tournament/storyworld_sae/gym").glob("*.py"))
             if p.name in ("oracle.py","prompts.py","score.py")},
        request_plan_sha256=digest(plan_file.read_bytes()),
        raw_wire_log_snapshot_sha256=digest(b"".join(line+b"\n" for line in raw_file.read_bytes().splitlines()[:len(raw)])),
        evaluator_worlds_sha256=digest((BANK/"evaluator/worlds.json").read_bytes()),
        query_and_condition_summaries=group_summary)
    write(OUT/"oracle-verification.json",verdict)
    print(json.dumps(dict(wire_requests=len(raw), outcomes=len(outcomes),
        eval={k:{f:v[f] for f in ("requested","completed","exact","actual_inspections","terminal_executions",
                                  "actual_inspection_secret_ending","preobserved_E3_secret_ending")}
              for k,v in group_summary.items() if k.startswith("evaluation/")})))
    return verdict


if __name__ == "__main__":
    report()
