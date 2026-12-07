# SW-ROTATE-11 | Fourth-order coded beliefs and learned cavity updates

**REDESIGN_OR_PILOT_ONLY for learned recurrence.** Registered in 1a7d42d20459b48c569b6a82d70f2b95bbafbd2c on research/sw-rotate-11, stacked on [SW-ROTATE-10](https://github.com/MoralityLabAI/BPD/tree/54f7a06e1b0a4411890a2790defaaedb750ab93c/research/sw_rotate_10). No native model, protected cohort, GPU or confirmation data.

## Structural certificate
Eight independent weight-four parity characters on 16 physical bits generate a dimension-eight binary code, minimum nonzero weight four. Each logical assignment has 256 physical preimages. Conditioning on reports depending only on those characters cannot create Fourier support outside their span. Every nonconstant physical moment of degree at most three is therefore exactly zero, even after a logical parity query. The eight target parities are fourth-order physical moments. Exhaustive code checks apply to every generated family; numerical independent boundary-mask DP vs quotient enumeration: 4,896 moment comparisons (eight audit families, 17 scenarios, 36 moments); explicit 65,536-state lift on first audit family: 11,832 low-order and 136 target checks; 64 single-character full-dose orthogonal controls with equal norm, zero dot product, uniform lower moments, valid mass and zero projection on the designated target. This is an algebraic finite construction with numerical audits, not a formal Lean proof.

For a task identifying target logical spin i, a query of logical spin j at reliability q_j yields a fair report y and posterior target mean y(2q_j-1)C_ij, where C_ij is the exact conditional logical correlation before the query. Optimal expected reward is .5+.5 max_j |(2q_j-1) C_ij|. A decoder restricted to physical marginals of degree <=3 after conditioning is at chance; it cannot separately read the report or high-order factors. The student has the logical graph and supplied parity-coordinate reduction, not raw physical samples from which it must discover the code. Task-conditioned one-query allocation is not sequential two-query adaptation.

## Development results
192 train, 64 development, 64 separate calibration families, eight targets each. Independent seed schedules frozen in REGISTRATION.md. Three paired fit seeds, nine CPU fits, 256 AdamW updates, batches of 16 families. Shared inputs and supervision, four synchronous passes, same full graph on each pass. R tied width16, 97 parameters; U untied width16, 388 parameters, same nominal local MLP arithmetic; P untied width4, 100 parameters, one-quarter local MLP arithmetic. Per arc per target per pass MLP MACs 80/80/20 respectively; excludes analytical cavity update, scatter and readout. No wall-clock-matched claim. BP is clamped sum-product and uses supplied connectivity. All fitted terminal train MAEs .00904–.01221, below .04 gate. Query choice uses absolute estimated correlation times report reliability, sign decoder shared. Truth integrates the exact posterior and query report; ties in predictions use a fair randomized decision.

| Policy | Expected reward | Correlation MAE |
|---|---:|---:|
| Exact J | 86.9905% | 0 |
| Low-order M | 50.0000% | .364690 |
| Hindsight fixed query | 69.4816% | 0 |
| Direct query | 75.4517% | .239690 |
| Maximum-weight forest path | 85.6154% | .070113 |
| BP1 | 86.7573% | .024878 |
| BP2 | 86.9469% | .005329 |
| BP4 | 86.8820% | .011330 |
| BP8 | 86.8888% | .011268 |
| R1 | 86.7586% | .028177 |
| R2 | 86.9651% | .006738 |
| R3 | 86.9128% | .009883 |
| R4 | 86.8960% | .011579 |
| U1 | 86.7311% | .024780 |
| U2 | 86.9654% | .006914 |
| U3 | 86.9665% | .006794 |
| U4 | 86.9502% | .008771 |
| P1 | 86.7403% | .025147 |
| P2 | 86.9682% | .007289 |
| P3 | 86.9270% | .009504 |
| P4 | 86.8953% | .010940 |

Eight registered contrasts in percentage points, W/T/L families: primary R4-BP4 +.014064 (2/59/3); R4-R2 -.069085 (5/52/7); R4-U4 -.054159 (1/57/6); R4-P4 +.000697 (1/60/3); J-M +36.990528 (64/0/0); J-fixed +17.508948 (64/0/0); J-BP4 +.108567 (11/53/0); J-path +1.375092 (40/24/0). Every arm and depth retained. R4 vs BP4 recovery/corruption 4/4 (1503->1503 optimal decisions across 1536 nested target/fit decisions); R4 vs R2 9/20 (1514->1503). For fitted and BP arms, query-only expected reward equals end-to-end reward at displayed precision. M with exact decoder gets 57.5887% from its fixed tie query; path with exact decoder 85.8938%. The active-query structural gate passes (17.51 pp); best analytical BP2 leaves only .04364 pp oracle headroom, below 8 pp. Learned gain gate fails. This supports no inference of equivalence or native recurrent mechanism.

## Matched controls and EvalMath
Single-character directions at the uniform physical reference are valid at full norm; moving target coefficient to a degree-four character outside code span is exactly target-orthogonal and therefore target-inert by construction. These controls are structural certificates, not behavioral learned-model nulls. The registered learned-model sham is R4 seed-swap variability at same dose. Development maximum 1.4965 pp, separate 64 calibration maximum .2334 pp, nominal 95/95 rank 64 conditional on independent units. Shared fits and one graph generator make independence unaudited. Family is unit; eight targets and all three paired fits nested. Science floor 8 pp, rounded preflight grid 1e-6, target 15 pp, 8 comparisons, hypothetical 64 units, unsealed readout. Upstream EvalMath source blob 0ff062f76f5534d9f18425f986ae3e750397f50c matched locally; strict exit 2. Rounded primary .0140625 pp, sigma .104581 pp, estimated MDE 8.04675 pp at hypothetical 64 and required 8 units at hypothetical target; observed primary below floor and analytically impossible to reach target in this design. No confirmation release.

## Verification and reproduction
Python 3.13.5, NumPy 2.3.5, PyTorch 2.10.0+cpu, deterministic algorithms, one CPU thread, OPENBLAS_NUM_THREADS=1 and OMP_NUM_THREADS=1. Initial tool launches failed before executing training (unsupported yield_time_ms argument, then streaming execution unavailable); regular process completed. Exact executed source git blob a63bd1ec2f28a84599dac57efaf586024c5874ad. Full training repeated; summary, pilot, all raw rows and nine weight receipts byte-identical. GitHub holds lossless 46,080 discrete query/sign action bytes, 128 families x45 policies x8 targets, base64(zlib(raw)), row-major, first development then calibration, lexically sorted arm keys as in verify.py, encoding 3*query+sign+1. Original graphs, exact correlations and rewards regenerate from source and seed schedule; full MAE arrays and weights regenerate from deterministic fits, not stored as full JSON in Git. Summary contains each fitted weight digest. Full raw local archive contains weights and rows. Raw SHA-256 digests pinned in verify.py. Local verifier rederived all rewards, query-only aggregates, eight contrasts, recovery/corruption and paired preflight inputs including external max from compact actions and regenerated public graphs, and checked byte hashes of full replay. Source, report, registration and compact receipts SHA-256-locked. Hosted CI and cross-host replay not run.

```sh
sha256sum -c SHA256SUMS
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python verify.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python run.py replay
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python verify.py replay
python preflight.py --pilot pilot.json --strict --out replay-preflight.json
# expected exit 2; then
cmp PREFLIGHT.json replay-preflight.json
```

## Next decision
Keep this as an exact fourth-order identifiability and active-query benchmark, plus a negative learned residual diagnostic. For SW-ROTATE-12, first build an identifiable frustrated factor-graph distribution with prospectively certified >=8 pp gap above a strong same-budget analytical baseline, using truncated computation or unknown reliability with matched information. Stop before training if the analytic gate fails. Explicitly model how an agent can recover latent parity structure from observations instead of supplying its quotient coordinates, and use an independent graph-family readout and meaningful non-inert dose-matched behavioral controls. No native BPD activation or transformer scaling on the present near-ceiling task.
