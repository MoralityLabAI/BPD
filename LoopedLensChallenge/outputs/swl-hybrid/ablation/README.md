# Zero-component control

The same 72 cached development prompts were scored with the official local exact-string judge. The control sets the component edit to zero before the same native logit lens and 50:50 coda probability blend. All seven direct readouts stayed identical for every prompt.

| Readout | Passes | Wins vs cached coda | Losses vs cached coda |
|---|---:|---:|---:|
| Cached coda | 28/72 | — | — |
| Component-3 hybrid | 30/72 | 2 | 0 |
| Zero-component blend | 30/72 | 2 | 0 |

Both blends gained the same roots, `multihop_st/birthstone-emerald-month` and `multihop_st/multihop-au-t1-w101c2-mh-v6-tungsten-74`. The two blends agreed on all 72 root outcomes. The learned edit changed the ordered top ten on 47, 52 and 37 prompts at visits 17, 29 and 41, respectively.

The zero-component blend reproduced the full two-root gain on this development pool. [Official scorer results](scores.json) | [All paired root outcomes](paired.jsonl) | [Execution receipt](receipt.json)
