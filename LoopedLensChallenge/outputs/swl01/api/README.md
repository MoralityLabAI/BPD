# Hosted SWL01 behavior

Tinker returned the exact registered free Inkling-2-Mini model identifier. The primary panel used low reasoning effort, a 512-token completion cap, temperature zero and one in-flight request. Each action, belief and code response was checked against the exact SWL01 oracle. [Free model documentation](https://tinker-docs.thinkingmachines.ai/changelog/) | [Endpoint preflight](endpoint-receipt.json)

The transport ledger contains 191 recorded requests, including the synthetic authentication test and model-requested follow-ups. The service reported 131,654 total tokens and 116 length-limited replies. A length-limited reply receives no exact credit in the planned denominator. The verification receipt records counts per root, stage, split and condition. [Receipt](oracle-verification.json) | [Wire responses](raw-requests.jsonl)

## Fixed six-root evaluation panel

| Condition | Planned | Requested | Completed | Oracle-exact | Actual inspections | Secrets after actual inspection | Secrets with supplied E3 measurement |
|---|---:|---:|---:|---:|---:|---:|---:|
| Table action | 24 | 24 | 6 | 6 | 0 | 0 | 1 |
| Table belief | 24 | 24 | 18 | 18 | 0 | 0 | 0 |
| Table code | 24 | 24 | 6 | 6 | 0 | 0 | 0 |
| Foregrounded-clue action | 24 | 24 | 6 | 6 | 0 | 0 | 0 |
| Compact action | 24 | 24 | 5 | 5 | 0 | 0 | 1 |
| Assisted action | 24 | 24 | 7 | 7 | 0 | 0 | 1 |

Action exactness measures the selected action's expected value. A secret ending requires an executed, model-supplied exact code and an actual or supplied B measurement. These outcomes are reported separately.

## Additional train and calibration requests

| Condition | Planned | Requested | Completed | Oracle-exact | Actual inspections | Secrets after actual inspection | Secrets with supplied E3 measurement |
|---|---:|---:|---:|---:|---:|---:|---:|
| calibration table action | 16 | 15 | 4 | 4 | 0 | 0 | 4 |
| calibration table belief | 16 | 12 | 11 | 10 | 0 | 0 | 0 |
| calibration table code | 16 | 12 | 4 | 4 | 0 | 0 | 0 |

## Separate E2 compact diagnostic

The six fixed evaluation roots each received compact unassisted action, belief and code prompts with effort 0.0 and a 2,048-token completion cap. These outcomes are reported separately from the primary panel. [Frozen plan](higher-cap-plan.json) | [Exact receipt](higher-cap-summary.json) | [Wire responses](higher-cap-raw.jsonl)

| Condition | Planned | Requested | Completed | Oracle-exact | Actual inspections | Secrets after actual inspection | Secrets with supplied E3 measurement |
|---|---:|---:|---:|---:|---:|---:|---:|
| Action | 6 | 6 | 6 | 6 | 1 | 1 | 0 |
| Belief | 6 | 6 | 6 | 6 | 0 | 0 | 0 |
| Code | 6 | 6 | 4 | 4 | 0 | 0 | 0 |

## Replays with the provider’s full-context allowance

The separately frozen replay selected the two length-limited numeric-effort code queries first, followed by all 96 length-limited low-effort evaluation queries in their original order. Each kept its original prompt and effort. The API parameter for a client completion cap was omitted. Tinker documents a 64K context for this free model and generation up to the end of the context when the parameter is unset. 107 wire requests were recorded, including model-requested follow-ups. Completion lengths recorded so far range from 223 to 2,706 tokens (median 718). [Pricing and free context](https://thinkingmachines.ai/tinker/pricing/) | [Endpoint output default](https://tinker-docs.thinkingmachines.ai/inference/openai/chat-completions/) | [Frozen replay plan](full-allowance-plan.json) | [Oracle receipt](full-allowance-summary.json)

| Condition | Planned | Requested | Completed | Oracle-exact | Actual inspections | Secrets after actual inspection | Secrets with supplied E3 measurement |
|---|---:|---:|---:|---:|---:|---:|---:|
| Replay at effort 0.0 | 2 | 2 | 2 | 2 | 0 | 0 | 0 |
| Replay at effort low | 96 | 96 | 96 | 96 | 4 | 4 | 1 |

These queries were selected from earlier length failures. Replay results supplement the original panels, whose requested counts and failures remain part of their score.

| Condition | Original finals | Original length stops | Replay finals | Replay exact | Replay secret endings after inspection | Replay realized utility mean (n) |
|---|---:|---:|---:|---:|---:|---:|
| Table action | 6/24 | 18 | 18/18 | 18/18 | 1 | 16/9 (n=18) |
| Table belief | 18/24 | 6 | 6/6 | 6/6 | 0 | — |
| Table code | 6/24 | 18 | 18/18 | 18/18 | 0 | — |
| Foregrounded-clue action | 6/24 | 18 | 18/18 | 18/18 | 1 | 19/9 (n=18) |
| Compact action | 5/24 | 19 | 19/19 | 19/19 | 1 | 34/19 (n=19) |
| Assisted action | 7/24 | 17 | 17/17 | 17/17 | 1 | 29/17 (n=17) |
| E2 compact code at effort 0.0 | 4/6 | 2 | 2/2 | 2/2 | 0 | — |

The utility receipt also reports exact initial expected action values and conditional executed-policy utility. Repeated inspections of the same root across presentations count as separate executions of one root. [Per-condition counts, exact utilities and secret-ending rows](full-allowance-by-condition.json)
