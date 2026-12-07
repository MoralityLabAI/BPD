# SW-ROTATE-09 | posterior calibration and correlated hidden switches

**REDESIGN_OR_PILOT_ONLY.** Parent [SW-ROTATE-08](https://github.com/MoralityLabAI/BPD/tree/665ccd32c1bbff99f0021d2e9d2a871a460ba380/research/sw_rotate_08). Registration 233dc281b5cfd0c2d2587fc6aa2cd329616920dd; executed runner blob e9bf6fc067e421cdfc80b960051e527b6a3e80ab. Finite synthetic numerical experiment, development only. No native transformer, protected data, GPU, or confirmation.

## Stage A: calibration

The 108 rows exhaust the previous independent local feature support, including target duplicates with unused query reliability; 48 fixed off-grid rows are diagnostic. The exact likelihood calculation and log-odds identity agreed within 1.12e-16. The same 129-parameter raw tanh/sigmoid MLP architecture as the earlier pilot was fit by direct full-table float64 Adam, 2048 steps, three seeds. Unlike 08, training uses direct local supervision, full batches, more updates and float64 instead of end-to-end propagation loss and float32. These changed conditions preclude attributing the difference solely to one factor. Logit OLS fits known sufficient statistics; residual OLS restores the deliberately omitted query evidence. These structured models are transparent controls, not equal-compute neural competitors.

| Model | On-grid MAE | Off-grid MAE | On-grid max error | Off-grid max error |
|---|---:|---:|---:|---:|
| Raw MLP 901 | .0182843 | .0450927 | .0815070 | .1435989 |
| Raw MLP 902 | .0113627 | .0359666 | .0462002 | .1270124 |
| Raw MLP 903 | .0150360 | .0388319 | .0837499 | .1464719 |
| Exact local Bayes | 2.40e-17 | 2.52e-17 | 1.11e-16 | 1.11e-16 |
| Logit OLS | 1.42e-16 | 1.23e-16 | 5.56e-16 | 5.56e-16 |
| Omitted query | .155951 | .183104 | .45 | .574495 |
| Fitted query residual | 3.52e-17 | 2.93e-17 | 1.67e-16 | 1.11e-16 |

Raw on-grid and structured fidelity gates both pass. OLS recovers intercept approximately zero, three coefficients approximately one; query residual coefficient .9999999999999999. All weights, targets and predictions retained. Off-grid results are not evidence for arbitrary unknown observation laws.

## Stage B: exact finite correlated-switch model

64 development graph seeds, 64 disjoint calibration seeds, eight solver audit seeds; six layers, eight nodes, two random permutations per layer. Each switch is an independent fair bit only at stay probability rho=.5; rho=.75 and .9375 create symmetric Markov dependence. All arms share the complete graph, uniform-marginal public evidence instances, known channel reliability and exact hypothetical query-report probabilities. Initial reports are sampled uniformly as public evidence, not from the prior-predictive law. Posterior integration is conditional on those instances. Eight start symbols per family, three repeated regimes. No realized hidden switch or second report is provided to the selector. Exact joint propagation tracks the previous switch and current node; 2496 distribution checks against full enumeration passed, including 832 independence comparisons against local and product-marginal propagation. Numerical float64 tolerance 1e-12, not a formal rational certificate.

J uses exact joint law; M uses product of exact smoothed posterior marginals; L uses independent local Bayes with correct marginal prior but ignores other reports. The three raw fitted calibrators receive the same local features as L. Fixed query is optimized on the eight solver/audit families (zero-based layer indices 0,4,4); hindsight fixed chooses the best query for each graph but cannot adapt query to the start node. Entropy maximizes expected queried-switch entropy reduction. Entropy and fixed use exact downstream destination decoder; other arms' end-to-end readouts use their own predicted destination laws. Query-only readout scores chosen query with the exact decoder and isolates query selection.

| Arm | rho=.5 | rho=.75 | rho=.9375 |
|---|---:|---:|---:|
| J joint | 33.9304% | 43.5150% | 70.0097% |
| M exact marginals, product | 33.9304% | 41.2997% | 65.6184% |
| L local independent | 33.9304% | 30.4415% | 23.5507% |
| MLP901 local | 33.8760% | 30.0298% | 23.3142% |
| MLP902 local | 33.9172% | 30.3697% | 23.6452% |
| MLP903 local | 33.8862% | 30.2392% | 23.6110% |
| Entropy + exact decoder | 32.5005% | 41.7590% | 69.3183% |
| Train-fixed + exact decoder | 30.1812% | 38.7760% | 66.1756% |
| Hindsight-fixed + exact decoder | 32.9052% | 42.4873% | 69.6641% |
| No query | 28.0236% | 36.8476% | 63.2017% |
| T scaled true correlation | 33.9304% | 41.4358% | 66.7654% |
| S0 matched sham | 33.9304% | 41.2135% | 65.4110% |
| S1 matched sham | 33.9304% | 41.1618% | 65.6922% |
| S2 matched sham | 33.9304% | 41.2701% | 65.5853% |

Primary J-M at rho=.9375: +4.39127 pp (50 wins / 14 ties / 0 losses); registered secondary effects in pp (win/tie/loss): J-L +46.45895 (64/0/0), J-M query-only +0.73697 (32/32/0), J-L query-only +3.22075 (43/21/0), M-L +42.06768 (64/0/0), J-entropy +0.69143 (33/31/0), J-hindsight +0.34558 (31/33/0), T-mean(S0,S1,S2) +1.20254 (30/34/0). All eight declared contrasts retained. At high dependence, 259/512 product-marginal policies attain teacher-optimal reward; joint exact inference recovers 253, corrupts zero. This is tautologically favorable to an exact optimal teacher, not evidence of neural repair. Exact smoothed marginals recover most of the large local-model gap; correlation structure adds a modest remaining gain. At high correlation J query-only 70.0097%, M 69.2727%, L 66.7889%; local calibration by itself cannot resolve the dependency misspecification. J-M primary misses 8 pp advancement minimum. No claim of equivalence or native mechanism.

## Matched-dose control

For each evidence scenario, Q=product of true marginals, delta=P-Q. Random XOR translations of assignment indices preserve zero marginal sums and L2 norm. A common feasibility scale alpha ensures all four directions remain in the simplex without clipping or renormalizing. Every resulting mass, nonnegativity, marginal and actual post-intervention L2 equality asserted at tolerance 1e-12. At rho=.9375 mean alpha .039405, actual L2 .016787 vs full residual .306012, mean true-sham distance .024039; no zero-norm scenarios. At rho=.75 alpha .031849, actual .004997, full .144982. At rho=.5 residuals numerical zero; all four policies coincide. Mean actual relative scale is small because the common feasible region is bounded by low-probability cells. T vs shams is dose matched at scaled alpha only; full J-M is a different, unscaled contrast. The shams are a direction-sensitivity diagnostic, not an independently established causal null for the full primary. Three seed-fixed masks per family; the two sham differences share S0. No extrapolation of scale-specific effects.

## Strict preflight and provenance

Python 3.13.5 ran exact upstream preflight source, Git blob 0ff062f76f5534d9f18425f986ae3e750397f50c and SHA-256 c2621a7900930f81ed53799ce439ee1c8f2d7006918a04ef57b5381630d15494. Local pilot reconstructed from printed integer receipts and verified byte-identical to remote Git blob d79f5be826f7501cac928f1401e089c2d0151e04, SHA-256 dfaa5fa75aceb97dcb9bf46bd6b65b21ed5bffec2c2f372b992faff8dd207a40. Strict exit 2, output SHA-256 5f6e85bb7762b5eba3201e4cae8618657eff5f3c418081bd24de9f26de857555. Mean primary 4.39127 pp, sigma 3.93580 pp. Dev worst sham 6.5256 pp; separate calibration maximum 7.8350 pp, nominal 95/95 rank 64 conditional on independent families. Scientific floor 8 pp, planning target 15 pp, rounded measurement resolution 1e-6, eight comparisons, 64 hypothetical confirmation units. Conditional normal approximation MDE 9.7593 pp and 8 units at the hypothetical target; observed effect below floor. Families share one procedural generator and some fitted functions, independence unaudited, readout exposed; no confirmation generation. Evidence tiers: finite numerical structural checks and exploratory synthetic family contrasts.

Full JS CPU isolate ran repeatedly, byte-identical serialized outputs; re-executed locked runner from remote source and compared local calibration, summary, audit and pilot objects before archiving all 128 graph roots. Standalone Node.js replay and hosted CI not yet verified. Source, all calibration weights and predictions, complete action/expected reward/dose receipts and preflight archived. State posterior vectors reconstructible from seed and source rather than stored separately. No external data or weights.

Replay from bundle directory:
```sh
sha256sum -c SHA256SUMS
node verify.cjs
node run.cjs > replay.json
node verify.cjs replay.json
python preflight.py --pilot pilot.json --strict --out replay-preflight.json
# expected exit 2; then
cmp PREFLIGHT.json replay-preflight.json
```

## Next decision

Keep 09 as a negative advancement result. A stronger gym needs task-relevant dependence that survives an exact marginal decoder and creates a larger joint-versus-product headroom (e.g., parity-sensitive downstream objectives with identical one-switch marginals, latent shared reliability, or graph branches that merge conditionally). Freeze analytic enumeration and strong marginal/joint baselines first, then learn only the residual correlation message under identical public evidence, with balanced independent families and a simplex-preserving intervention of usable dose. Compare exact inference, factorized inference and learned residuals with query-only and end-to-end readouts; no native transformer training or confirmation until fidelity, headroom and meaningful null calibration gates pass.
