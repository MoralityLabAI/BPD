"""Render the final exact-oracle summary and transport limits for the hosted arm."""
import json
from statistics import median

from run import OUT


def read(name):
    return json.loads((OUT/name).read_bytes())


def row(label, result):
    return (
        f"| {label} | {result['planned']} | {result['requested']} | {result['completed']} | "
        f"{result['exact']} | {result['actual_inspections']} | {result['actual_inspection_secret_ending']} | "
        f"{result['preobserved_E3_secret_ending']} |"
    )


def main():
    audit=read("oracle-verification.json")
    labels={"action_table":"Table action","belief_table":"Table belief","code_table":"Table code",
            "action_foreground":"Foregrounded-clue action","action_compact":"Compact action",
            "action_assisted":"Assisted action"}
    header=["| Condition | Planned | Requested | Completed | Oracle-exact | Actual inspections | Secrets after actual inspection | Secrets with supplied E3 measurement |",
            "|---|---:|---:|---:|---:|---:|---:|---:|"]
    lines=["# Hosted SWL01 behavior", "",
           "Tinker returned the exact registered free Inkling-2-Mini model identifier. "
           "The primary panel used low reasoning effort, a 512-token completion cap, temperature zero and one in-flight request. "
           "Each action, belief and code response was checked against the exact SWL01 oracle. "
           "[Free model documentation](https://tinker-docs.thinkingmachines.ai/changelog/) | "
           "[Endpoint preflight](endpoint-receipt.json)", "",
           f"The transport ledger contains {audit['wire_requests']} recorded requests, including the synthetic authentication test and model-requested follow-ups. "
           f"The service reported {audit['token_counts'].get('total_tokens',0):,} total tokens and "
           f"{audit['non_stop_finish_reasons'].get('length',0)} length-limited replies. "
           "A length-limited reply receives no exact credit in the planned denominator. "
           "The verification receipt records counts per root, stage, split and condition. "
           "[Receipt](oracle-verification.json) | [Wire responses](raw-requests.jsonl)", "",
           "## Fixed six-root evaluation panel", "", *header]
    groups=audit["query_and_condition_summaries"]
    for key,label in labels.items():
        lines.append(row(label,groups[f"evaluation/{key}"]))
    lines.extend(["", "Action exactness measures the selected action's expected value. A secret ending requires an executed, model-supplied exact code and an actual or supplied B measurement. These outcomes are reported separately."])
    non_eval=[]
    for key,result in sorted(groups.items()):
        split,condition=key.split("/")
        if split!="evaluation" and result["requested"]:
            non_eval.append(row(f"{split} {labels[condition].lower()}",result))
    if non_eval:
        lines.extend(["", "## Additional train and calibration requests", "", *header, *non_eval])
    diag=OUT/"higher-cap-summary.json"
    if diag.is_file():
        experiment=read(diag.name)
        lines.extend(["", "## Separate E2 compact diagnostic", "",
            "The six fixed evaluation roots each received compact unassisted action, belief and code prompts with effort 0.0 and a 2,048-token completion cap. "
            "These outcomes are reported separately from the primary panel. "
            "[Frozen plan](higher-cap-plan.json) | [Exact receipt](higher-cap-summary.json) | [Wire responses](higher-cap-raw.jsonl)", "",
            *header])
        for key,result in experiment["groups"].items():
            lines.append(row(key.removeprefix("highcap_compact_").capitalize(),result))
    full=OUT/"full-allowance-summary.json"
    if full.is_file():
        uncapped=read(full.name)
        wire=(OUT/"full-allowance-wire.jsonl").read_bytes()
        rows=wire.splitlines() if wire.endswith(b"\n") else wire.splitlines()[:-1]
        replies=[json.loads(item) for item in rows]
        lengths=[r["response"]["usage"]["completion_tokens"] for r in replies
                 if r.get("response") and "completion_tokens" in (r["response"].get("usage") or {})]
        length_sentence=(f"Completion lengths recorded so far range from {min(lengths):,} to "
                         f"{max(lengths):,} tokens (median {median(lengths):,.0f})." if lengths else "")
        lines.extend(["", "## Replays with the provider’s full-context allowance", "",
            "The separately frozen replay selected the two length-limited numeric-effort code queries first, "
            "followed by all 96 length-limited low-effort evaluation queries in their original order. "
            "Each kept its original prompt and effort. The API parameter for a client completion cap was omitted. "
            "Tinker documents a 64K context for this free model and generation up to the end of the context when the parameter is unset. "
            f"{uncapped['recorded_wire_requests']} wire requests were recorded, including model-requested follow-ups. "
            f"{length_sentence} "
            "[Pricing and free context](https://thinkingmachines.ai/tinker/pricing/) | "
            "[Endpoint output default](https://tinker-docs.thinkingmachines.ai/inference/openai/chat-completions/) | "
            "[Frozen replay plan](full-allowance-plan.json) | [Oracle receipt](full-allowance-summary.json)", "",
            *header])
        for group,result in uncapped["by_effort"].items():
            lines.append(row(f"Replay at effort {group}",result))
        lines.extend(["", "These queries were selected from earlier length failures. Replay results supplement the original panels, whose requested counts and failures remain part of their score."])
        by_condition = OUT/"full-allowance-by-condition.json"
        if by_condition.is_file():
            breakdown=read(by_condition.name)["conditions"]
            lines.extend(["", "| Condition | Original finals | Original length stops | Replay finals | Replay exact | Replay secret endings after inspection | Replay realized utility mean (n) |",
                          "|---|---:|---:|---:|---:|---:|---:|"])
            for condition,data in breakdown.items():
                orig=data["original"]
                replay=data["uncapped"]
                eligible=data["uncapped_target_n"]
                label=labels.get(condition,"E2 compact code at effort 0.0")
                utility=replay["realized_terminal_reward"]
                realized=(f"{utility['mean']} (n={utility['n']})" if utility["n"] else "—")
                lines.append(f"| {label} | {orig['finals']}/{orig['n']} | {data['original_finish_reasons'].get('length',0)} | "
                             f"{replay['finals']}/{eligible} | {replay['exact']}/{eligible} | "
                             f"{len(replay['actual_inspection_secret_endings'])} | {realized} |")
            lines.extend(["", "The utility receipt also reports exact initial expected action values and conditional executed-policy utility. Repeated inspections of the same root across presentations count as separate executions of one root. "
                          "[Per-condition counts, exact utilities and secret-ending rows](full-allowance-by-condition.json)"])
    (OUT/"README.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
