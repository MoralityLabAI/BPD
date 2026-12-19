# RLT-MAXIMIN-02: privileged dose-response and joint-margin diagnostic

## Decision
The one-write margin objective and worst-CE comparator produced exactly the
same all-four success mask on the 512 recipients at the original dose
(85/512, 16.60%; 0 paired gains, 0 losses; all four roots tied).
Retire the objective-only contrast under this recipe. The pinned EvalMath
strict preflight returned NO_POSITIVE_PILOT_SIGNAL, exit 2. The observed
sham differences are all zero, and the four-root pilot cannot calibrate
the 95/95 sham tolerance or support a positive zero-variance extrapolation.

## Physical dose and witnessed recovery
All rows have 512 recipient prefixes from four independently fitted
model/symbol environments in one unary algebra. All-four denotes II, IX,
XI and XX simultaneously correct. Full2 is all 16 two-step words. Full20
also includes single-step words, for which two-write spends half the dose.
The dose is the cumulative per-token chord divided by original L radius.
H is not directly edited. Each L edit preserves its current radius.

| Dose/r | Once all-four | Repeat all-four | Once full2 | Repeat full2 | Once full20 | Repeat full20 |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| .5 | 6 | 5 | 6 | 5 | 3 | 3 |
| 1 | 85 | 42 | 84 | 42 | 18 | 8 |
| 1.5 | 180 | 107 | 179 | 107 | 100 | 18 |
| 1.9 | 199 | 166 | 199 | 166 | 137 | 29 |

Rows show final restart selection by highest actual minimum full-head
margin. Gross reset corruption for selected once/repeat at dose 1.9 was
5/7168 and 1/7168. Neither schedule approaches the 80% witnessed
simultaneous-recovery gate. The finite witness union over all explicit
candidates (including both restarts and controls) at or below each
cap has counts [6,85,180,232] for once and [5,42,107,166] for repeat.
This improves the achieved once lower bound at 1.9 to 45.31%.
It is a recipient-specific existence witness, not a policy score or
global upper bound. We do not infer that the remaining states are infeasible.

## Geometry and interpretation
On a sphere of radius r, a chord d*r corresponds to angle
2*asin(d/2), for 0<=d<=2. The largest tested one-write chord 1.9r
is about 143.61 degrees. The two-write directions have separate
recipient/first-operation parameters, no second-operation conditioning,
and more degrees of freedom. They use equal total chord, not equal
parameter count. Neither schedule is a shared trainable lens.

The margin objective is softplus(-min reversible full-head target
margin) plus .25 mean reset CE, with the same reset term in the
worst-reversible-CE comparator. Both use 24 AdamW steps and two fixed
restart initializations, and the same final selection by minimum margin.
On these four roots, changing the objective alone did not deliver
additional correct recipients. The next informative contrast is
privileged L-only versus head-null H-only versus joint H/L edits,
with a common absolute displacement budget and all head/radius/chord
checks. The high FDN-07 joint H/L performance motivates that question,
but different optimization spaces and doses prohibit direct attribution.
Also distinguish solver failure from constraint infeasibility using
more restarts and exact geometric support where possible. Do not train
another recurrent lens until a privileged budget clears its gate.

## Verification and provenance
Registered source commit 681faf7204937f0fe05589f6d406a7589c8fae0b,
parent PR #318 head fe14f34d0368bf70c426988815fdc94fc714e0d7.
Four fresh designated seeds 1268201..1268204 and smoke 1268299;
no global seed-registry audit. CPU only; Python 3.13.5, torch
2.10.0+cpu, one thread. Source and protocol committed before the
four-root readout. The runner used the prior checked native-source
bridge, not a full checkout. All 3 unit tests passed. The smoke and
its replay each independently audited 133120 endpoints and reproduced
all root metadata and raw NPZ hashes. Four-root run completed in
103.428 seconds; independent audit of 532480 endpoints verified logits,
labels, restart selection, L-state geometry and cap envelopes, with
max recomputed error 3.242e-6 (<1e-4). Native state evolution was not
independently replayed by the audit. The full four-root run was not
replayed due to the bounded CPU budget; hosted CI and cross-host replay
remain unverified. A nonfatal environment startup warning is retained
in logs; run and strict preflight completed. All four seeds and all
52 scored arms per root are retained. No GPU, downloads, sealed
cohort access or merges.

EvalMath pin 814bc8f4bdac895f13c2811a204ba711503b8516, preflight.py
blob bc45006d675378ab963aae42dd3270939e25e150. Four independent
conditional model roots, one planned primary, 1/128 resolution,
+10 pp scientific minimum; hypothetical +20 pp target. All-zero
pilot effect and shams do not establish equivalence or a zero null
envelope. Statistical gate blocked; power unresolved; no confirmation.

## Replay
From full BPD checkout with CPU Torch and NumPy:
    python -m unittest research.bpd_foundations.rlt_maximin02.test_experiment -v
    python -m research.bpd_foundations.rlt_maximin02.experiment --smoke --out runs/maximin02-smoke
    python -m research.bpd_foundations.rlt_maximin02.audit runs/maximin02-smoke
    python -m research.bpd_foundations.rlt_maximin02.experiment --out runs/maximin02
    python -m research.bpd_foundations.rlt_maximin02.audit runs/maximin02
    python /path/to/pinned/EvalMath/skills/evalmath-mechinterp-power/scripts/preflight.py --pilot runs/maximin02/pilot.json --report --strict --out runs/maximin02/preflight-report.json

Raw arrays, receipt, audit, logs, pinned preflight and local bridge are
included in the offline archive. Its SHA-256 and file inventory are
recorded separately. No protected data or checkpoint downloads.
