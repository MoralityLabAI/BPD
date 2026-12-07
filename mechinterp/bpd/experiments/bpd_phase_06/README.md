# BPD-PHASE-06: analytical baseline challenge

Development-only verdict: REDESIGN_OR_PILOT_ONLY. Eight fresh shared-attention checkpoints, 4096 distinct readout roots, 8192 root-dose cases, two graph families, eight shuffle policies per checkpoint. Original-family context policy gains 2.856 pp over blind, but only 0.342 pp over analytical route mass, below the registered 2 pp floor. On shifted distractor-edge graphs, context loses 0.195 pp against zero and 0.928 pp against route mass.

| Policy | IID repair/harm/net | Shift repair/harm/net |
|---|---|---|
| Context | 131/22/+109 | 24/32/-8 |
| Gated context | 128/14/+114 | 12/21/-9 |
| Route mass | 125/30/+95 | 49/19/+30 |
| Successor mass | 125/30/+95 | 51/19/+32 |
| Shallow head | 89/44/+45 | 34/25/+9 |
| Blind | 64/72/-8 | 33/21/+12 |
| Graph only | 55/76/-21 | 25/27/-2 |
| Random | 55/70/-15 | 26/40/-14 |
| Bank oracle | 163/0/+163 | 70/0/+70 |

Three bank/fit roots overlapped another checkpoint's training set; readout roots remained globally disjoint from new training. Full split gate failed; unaffected five-model sensitivity yielded +0.117 pp on iid and -0.859 pp on shift versus analytical route. Pre/post strict preflight exited 2. Full frozen prediction and independent refit replay passed 32/32 conditions; 147456 direct selected-action cases had exact full-logit parity and max actual dose error 6.13e-7. CPU training+scoring 24.67 s, peak 513732 KiB. Local binary archive SHA256 eca44cbd45c894e45ad5e72cef911fa881bc6148f53785068a81fb5b036f0a11. No native BPD/Inkling experiment, CI or confirmation.

Source, protocol and audit implementations are retained in source0.json.zlib. Extract with Python zlib and json, then run from this directory alongside the PHASE-02 routing_extension. See the complete local report and receipts for all outcomes.
