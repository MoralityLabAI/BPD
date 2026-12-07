# SW-ROTATE-10 | parity-sensitive joint information and matched full-dose controls

**REDESIGN_OR_PILOT_ONLY.** Development follow-up to [SW-ROTATE-09](https://github.com/MoralityLabAI/BPD/tree/6555f45c5c9ee5df68f0c11e396f72510c3cce8e/research/sw_rotate_09). Registration 8130488ab9687afd8806b01ea52b8b3a5555f6c0, before sample scoring. Executed runner blob dbfd4d4b3a4f3642ee2d36e259d69efbf9f99886. Finite numerical model, not a native recurrent neural intervention. No GPU, protected data, or confirmation.

## Structural model

Eight uniform independent latent spins, ring plus two random chords, noisy edge parity observations with reliability 28/32, 30/32 or 31/32. Sample public reports from the prior-predictive model. All policies receive full graph, report signs and known reliability. Posterior on assignments has factors 1+t_e s_u s_v. Every factor is invariant under simultaneous sign flip of all spins. Consequently P(s_i=1 | evidence)=1/2 for every vertex, including after any additional parity report. This symmetry is exact, while numerical checks use float64 tolerance. The task predicts eight endpoint-pair parities (i,i+3 mod 8) with one additional noisy edge query per decision. Query outcome unknown at selection; exact predictive query-report probabilities supplied to every arm, a privileged common readout. All scores integrate both query outcomes and latent state. Tie sign zero denotes an independent fair prediction, not a third target. A representation containing only individual marginals and using that representation for target prediction has no parity information and scores .5. This is a restriction on the representation and decoder; a policy reading the raw graph and reports can compute parity without explicit enumeration of the full joint law.

Eight solver audit roots, 48 residual-fit roots, 64 disjoint development and 64 separate calibration graph seeds. Enumerate 256 assignments and independently compute signed boundary-mask partition/moment coefficients by edge-factor dynamic programming. 3,024 target/edge moment checks against enumeration (8 audit roots x21 scenarios x18 pairs) passed. All single-spin marginals and normalizations checked. 11,592 full-dose permutation controls (184 roots x21 scenarios x3 directions) checked for positivity, mass, uniform marginals, equal actual L2 norm and analytic target moment sign change. Exact here means finite summation within numerical tolerance; no formal rational proof claim.

## Propagation and fitted residual

Clamped loopy sum-product BP, source fixed at +1, others initialized at zero, uses same graph and evidence at every iteration. Eight distinct clamped source/target tasks, ten queried edges and both hypothetical outcomes plus unqueried scenario. Clamp, cavity equation, graph adjacency, and exact report probabilities are supplied. BP1/2/4/8 are deterministic analytic message-passing depths, not trained recurrence. Strong tree baseline computes path product on maximum absolute-weight spanning tree. Ridge F4 learns seven coefficients for a residual atop BP4, using 48x21x8=8,064 training correlations. Only residual readout fitted; no learned messages or neural training. Lambda .001. Train BP4 MAE .0658132, F4 .0653700; train expected reward 91.9039% and 91.8762%. No dev hyperparameter search. Fit coefficients are in summary.json. Exact posterior inference and fixed BP are strong specialized baselines; do not infer native model capability.

| Policy | Development expected reward | Query-only reward (exact decoder) | Correlation MAE |
|---|---:|---:|---:|
| J exact joint | 91.1466% | 91.1466% | 0 |
| M product single marginals | 50.0000% | 89.2711% | .764864 |
| Path tree | 87.7977% | 89.7153% | .320306 |
| BP1 | 66.7296% | 89.2810% | .514954 |
| BP2 | 87.6751% | 89.7187% | .193090 |
| BP4 | 90.5131% | 90.8289% | .071573 |
| BP8 | 90.1172% | 90.7622% | .101889 |
| F4 residual | 90.6446% | 90.9175% | .069702 |
| Fixed train-chosen edge index6 | 89.2983% | 89.2983% | 0 |
| Hindsight fixed edge | 90.9350% | 90.9350% | 0 |
| Entropy query | 90.8037% | 90.8037% | 0 |
| No query, exact decoder | 88.7853% | n/a | n/a |
| S0 | 47.7237% | 91.1466% | .814292 |
| S1 | 48.4231% | 91.1466% | .789854 |
| S2 | 48.0047% | 91.1466% | .807944 |

Registered eight contrasts in pp (wins/ties/losses): primary J-M +41.14665 (64/0/0); J-path +3.34897 (32/32/0); BP8-BP2 +2.44211 (43/15/6); J-BP8 +1.02947 (27/37/0); F4-BP4 +.13149 (11/45/8); J-hindsight +.21162 (17/47/0); J-entropy +.34295 (18/46/0); J-mean(shams) +43.09617 (64/0/0). All reported; no equivalence/confirmation inference. J-M query-only descriptive +1.87556 pp; M's query scores all tie and select index0, so exact decoder supplies the missing joint information in that estimand. J-no-query +2.36134 pp. BP2->BP8 recovered 98 of 512 target policies to teacher-optimal reward, corrupted 19; 375 optimal initially, 454 finally. F4 vs BP4 recovered 11 and corrupted 7 (456->460 optimal). BP4 mean reward exceeds BP8 by .39593 pp, and BP8 correlation error is larger. Loopy BP can overcount evidence; this observed deterioration does not identify a unique failure mechanism. Learned residual is a small gain with negligible oracle headroom above BP4. Query selection alone has little headroom above the strongest fixed exact-decoder baseline. This is a task designed to expose the loss from a marginal-only representation, not a strong learned active-coordination benchmark.

## Full-dose direction control

Q uniform over all 256 assignments. For each hypothetical posterior P, define delta=P-Q. XOR translation of state labels gives S(s)=P(s XOR mask)=Q+permuted delta. Because Q is uniform, this preserves positivity, normalization, all individual marginals, and L2 distance to Q at **full dose**, without the feasibility downscaling used in 09. Mean actual L2 .533699, mean distance from original .752249, unchanged rate .0104167. All masks nonzero but global-flip symmetry can make a nonzero mask inert. Crucial interpretive detail: pair correlation under a mask equals original times a fixed sign for that target across every query outcome. Thus absolute correlations, query choice, and exact-decoder query-only reward are preserved; end-to-end changes isolate parity prediction direction. This is a matched corruption intervention on a finite probability representation, not a semantics-preserving null or a native model intervention. Mean sham reward 48.0505%; J-mean(shams) +43.09617 pp. Differences between randomized masks measure direction/label sensitivity; shared reference S0 means two differences are dependent. Conservative primary variation gate uses their absolute maxima as registered, not a proof of a mechanistic null.

## Strict preflight

Python 3.13.5 ran the exact upstream EvalMath script (blob 0ff062f76f5534d9f18425f986ae3e750397f50c, SHA-256 c2621a7900930f81ed53799ce439ee1c8f2d7006918a04ef57b5381630d15494). Local reconstructed pilot matched remote blob b5c6afc7d64c6c58fbf6609b40da8e9739e5f6ef, SHA-256 e1b2e3c1235af6468363ffee864931c8fe758ccb4e32b3363e5ba9acaa266c97. Strict exit 2; receipt blob e2981bf999d93435727c2e9b10f21e3e71689497, SHA-256 6418c0758554bcc4732f6af564de48fe48c648e4632efc8bd17e9e732c20dd90. Unit procedural family, eight targets and 21 scenarios nested, one shared fitted readout. Primary rounded mean .4114665, root sigma .0707149. Development worst sham .728241, separate 64-family calibration maximum .490542. Nominal 95/95 rank64 conditional on independent roots; independence unaudited. Science floor .08, actual conservative variation floor .728241, target .15 below floor; MDE .759850 at hypothetical 64 families and undefined 80% power sample size. Primary structural result exceeds science floor but misses variation gate. Readout unsealed. No confirmation generation. No causal neural inference.

## Reproduction

CPU JS isolate executed complete runner twice and serialized outcomes were byte-identical. Locked remote source re-executed to compare summary, audit, and pilot and to produce train/dev/cal archives. Full per-family graphs, correlations for 21 scenarios, query probabilities, fitted residual coefficient vector, action predictions and expected reward arrays, recovery/corruption and dose receipts are retained. Full 256-state probability vectors reconstructible from source; not separately stored. No external weights or data. Standalone Node cross-host replay and hosted CI unverified. Verify from this directory:
```sh
sha256sum -c SHA256SUMS
node verify.cjs
node run.cjs > replay.json
node verify.cjs replay.json
python preflight.py --pilot pilot.json --strict --out replay-preflight.json
# Expected exit 2
cmp PREFLIGHT.json replay-preflight.json
```

## Next decision

A clean follow-up should isolate correlation order with matched lower-order moments, using balanced parity factors of degree 3 or 4 whose full lower-order marginals agree. First prove identifiability and a task-relevant active-query gap above the best fixed and analytic propagation policies; current graph has a strong analytic solution and weak residual headroom. Use a structured target-orthogonal Walsh direction as a null, stratify by target support and null strength, and calibrate a non-inert physically matched intervention at a prospectively fixed dose. Separate an exact finite witness of representation loss from a genuinely learnable residual or recurrent mechanism test. Retain all current negative results; do not scale native model training or open confirmation.
