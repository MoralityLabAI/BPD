"""Compare original cohorts with the independently frozen full-allowance retry subset."""
from collections import Counter, defaultdict
from fractions import Fraction
import json

from run import OUT
from verify import rows

PRIMARY = ("action_table","belief_table","code_table","action_foreground","action_compact","action_assisted")
DIAGNOSTIC = "highcap_compact_code"


def endpoint_counts(ledger):
    counts = Counter()
    for r in ledger:
        if r["phase"]!="initial" or "/evaluation/" not in r["case_id"]:
            continue
        choice=(r.get("response",{}).get("choices") or [{}])[0]
        condition=r["case_id"].rsplit("/",1)[1]
        status=choice.get("finish_reason") or r.get("failure")
        counts[condition,status]+=1
    return counts


def metrics(records):
    def fraction(field):
        value=[Fraction(r[field]) for r in records if r.get(field) is not None]
        return dict(n=len(value),total=str(sum(value,Fraction())),
                    mean=str(sum(value,Fraction())/len(value)) if value else None)

    secret=[r for r in records if r.get("actual_inspection_secret")]
    preobserved=[r for r in records if r.get("externally_observed_E3_secret")]
    return dict(n=len(records), exact=sum(bool(r.get("correct")) for r in records),
        finals=sum(bool(r.get("complete_response")) for r in records),
        actual_inspections=sum(bool(r.get("actual_inspection")) for r in records),
        terminal_executions=sum(r.get("realized_reward") is not None for r in records),
        actual_inspection_secret_endings=[
            dict(root=r["root_id"],stage=r["evidence_stage"],condition=r["presentation"],
                 terminal_reward=r.get("realized_reward"),observed_B=r.get("measurement",{}).get("B"),
                 exact_code=r.get("submitted_code_exact"))
            for r in secret],
        actual_inspection_secret_root_count=len({r["root_id"] for r in secret}),
        supplied_E3_secret_ending_count=len(preobserved),
        initial_expected_action_utility=fraction("exact_oracle_action_value"),
        conditional_executed_policy_utility=fraction("conditional_expected_utility"),
        realized_terminal_reward=fraction("realized_reward"))


def compare():
    initial_wire=rows(OUT/"raw-requests.jsonl")+rows(OUT/"higher-cap-raw.jsonl")
    replays_wire=rows(OUT/"full-allowance-wire.jsonl")
    origin=endpoint_counts(initial_wire)
    uncapped=endpoint_counts(replays_wire)
    original=defaultdict(list)
    for line in rows(OUT/"case-outcomes.jsonl")+rows(OUT/"higher-cap-outcomes.jsonl"):
        if line["split"]=="evaluation":
            original[line["presentation"]].append(line)
    reevaluated=defaultdict(list)
    saved=json.loads((OUT/"full-allowance-summary.json").read_bytes())
    for line in saved["rows"]:
        reevaluated[line["presentation"]].append(line)
    groups={}
    for key in (*PRIMARY,DIAGNOSTIC):
        origin_n=24 if key in PRIMARY else 6
        assert len(original[key])==origin_n
        orig_length=origin[key,"length"]
        planned=len(reevaluated[key])
        assert planned==orig_length
        retries=sum(bool(r["initial_requested"]) for r in reevaluated[key])
        origin_finishes={m:n for (c,m),n in sorted(origin.items()) if c==key}
        replays_finishes={m:n for (c,m),n in sorted(uncapped.items()) if c==key}
        assert retries<=sum(replays_finishes.values())<=planned
        groups[key]=dict(original=metrics(original[key]),original_finish_reasons=origin_finishes,
            uncapped_target_n=planned,uncapped_initial_results_logged=sum(replays_finishes.values()),
            uncapped_finish_reasons=replays_finishes,
            uncapped=metrics([r for r in reevaluated[key] if r["initial_requested"]]))
    payload=dict(scope="Separate attempts. Uncapped replay targets selected by prior length status, no outcome pooling.",
                 frozen_uncapped_plan_sha256=saved["plan_sha256"],conditions=groups)
    (OUT/"full-allowance-by-condition.json").write_text(json.dumps(payload,indent=2)+"\n",encoding="utf-8")
    print({k:(v["original"]["finals"],v["uncapped_target_n"],v["uncapped"]["finals"],v["uncapped"]["exact"],
              len(v["uncapped"]["actual_inspection_secret_endings"])) for k,v in groups.items()})


if __name__=="__main__":
    compare()
