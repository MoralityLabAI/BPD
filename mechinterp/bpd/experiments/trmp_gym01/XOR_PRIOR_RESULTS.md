# TRMP-GYM-08A/B: source-gradient priors on anchored XOR

Executed with PyTorch 2.10.0+cpu, Python 3.13.5, one thread. Source Git blob hashes match the two executed scripts. Run from this directory:

```sh
python xor_prior.py > receipt_xor.json
python xor_controls.py > receipt_controls.json
```

## Model and verification

Independent 312-parameter recurrent factor-graph model, 12-wide hidden state, shared message/self maps. Eight base updates on pairwise XOR; anchors fixed in belief computation. Hand-engineered signed product messages use all other variables in each factor; 12 aggregation features feed the learned shared message matrix. Binary systems generated from a planted assignment, two anchors, a triangular set of equations, random variable relabeling, and redundant constraints. Integer GF(2) elimination independently proves full rank and consistency, checks the planted assignment, and supplies labels. Whole-instance scoring verifies every original relation with anchors clamped and checks equivalence to all-variable correctness. Exact elimination is a structural ceiling; this experiment tests learning and transfer, not a faster XOR solver.

Pairwise source graphs have arity 2. Mixed and ternary targets introduce arity-3 equations with unseen graph sizes and recurrent depth: base 12 variables/4 rounds, repair 18 variables/6 rounds with last 4 differentiated, evaluation 26 variables/10 rounds (24 unknown). The relation-aware product is supplied by the architecture; arity generalization is not learned from scratch. Two target families per root, 96 fresh evaluation systems each; all arms share examples within root. Independent model initialization/data seeds are the units, not variables or nested graphs.

Freeze all weights except the 12x12 message matrix after base training. Source prior is average of 8 independent source gradients, computed at original source checkpoint. Select normalized rank-two SVD of (1-alpha)*normalized target gradient + alpha*normalized source prior. Controls: target SVD2, unrestricted matrix rank (same truncated window), normalized prior from shuffled source labels on identical source graph batches, fixed random prior, prior from preceding target gradient (one-step momentum), source gradient rank-one SVD atoms with greedy two-atom projection. No fitted behavioral decomposition in this stage. All active arms verify update norm and rank bounds. One fresh gradient per block update rather than repeated stale edits. Invalid shuffled labels are negative controls only.

## 08A: access-matched and preliminary time-matched

3 tune roots 2800000..2800002, 4 dose values .025/.10/.20/.40, prior weights .25/.50, choose minimum mean development loss independently per method and 1/4 call regime. Fresh 8 roots 2810000..2810007. 528 tuning trials, 240 access trials including noop, 112 timed trials. Smoke roots 2799000/2799001 excluded.

| Arm | 1-call exact | 4-call exact | 4-call unknown-variable accuracy |
|---|---:|---:|---:|
| Target SVD2 | 1.95% | 9.77% | 67.56% |
| Unrestricted | 1.95% | 9.77% | 67.56% |
| Source prior | 6.12% | 28.97% | 75.86% |
| Shuffled prior | 1.63% | 5.53% | 64.93% |
| Random prior | 3.19% | 9.44% | 67.45% |
| Target momentum | 1.95% | 12.30% | 68.80% |
| Source atoms | 1.69% | 9.44% | 67.21% |

Source prior four-call exact +19.21pp (7/8 wins), but dose .40 vs .20 for target. Source fit cost mean 32.94ms across two targets. Preliminary 60ms process-CPU run reused four-call hyperparameters, target 35.35% exact, source 25.52%, momentum 34.51%. Realized charged times 60.007–66.785ms, no exhaustion. This motivates separate time-budget tuning and equal-dose controls.

## 08B: independent equal-dose and timed controls

3 separate tuning roots 2820000..2820002, 30 configurations per target (6 methods, three dose values, two nonzero prior mixing weights where applicable), 180 tuning trials. Tune each method under nominal 60ms charged CPU by maximum development exact solve rate, then lower loss, dose and alpha. Fresh 8 roots 2830000..2830007, 96 timed and 192 equal-dose trials. Equal dose .20 or .40, exactly four target gradients, alpha .50 for all prior/momentum arms (momentum first step has no prior). Timed and equal-dose diagnostics share fresh roots and evaluation graphs within stage. No separate confirmatory partition.

| Arm | Exact at .20 | Exact at .40 | Timed exact | Mean timed target calls |
|---|---:|---:|---:|---:|
| Target SVD2 | 11.07% | 17.06% | 44.86% | 21.19 |
| Unrestricted | 11.07% | 17.06% | 42.90% | 21.44 |
| Source prior | 18.36% | 35.35% | 48.50% | 15.25 |
| Shuffled prior | 0% | 0% | 30.34% | 17.00 |
| Random prior | 9.64% | 17.64% | 47.66% | 20.81 |
| Target momentum | 18.95% | 14.84% | 44.73% | 20.75 |

Equal .40 dose: source vs target +18.29pp exact, wins 7/8 roots; vs random +17.71pp, 8/8 roots. Family exact rates mixed 48.57% vs 29.30% target; ternary 22.14% vs 4.82% target. This supports a useful source prior under limited target access, with matched rank bound and physical update dose but unequal total gradient access and CPU.

Timed source .10/.50, target .10, random .10/.25, momentum .10/.25, unrestricted .10, shuffled .20/.25. Realized charged time 60.031–64.408ms; no stream exhaustion. Source prior beats target +3.65pp (5/8 roots), random +.85pp (5/8). Mixed source 63.54%, random 65.23%; ternary source 33.46%, random 30.08%. This does not establish a specific CPU-matched transfer advantage above random prior. Target-only and full-rank arms have effectively identical access-matched behavior here; no inference of mathematical rank equivalence beyond observed outcomes.

## Accounting and disposition

Charge relevant source construction once per two actual target families. Source cost includes source data generation, verification and 8 gradient calls. Shuffled prior uses same cached source batches and its measured cost excludes their generation, favoring that control in timing. Fixed random construction omitted from timing, also favoring control. Common base training, target stream generation, evaluation, tuning and process startup are excluded from per-arm time; rank checks included. Each arm runs once per root and stops at first update crossing budget. CPU-time results can vary on replay. Access-matched source has extra 8 source gradients, hence total compute differs. No claim of faster deployment or general cross-model transport. Two target families remain within binary linear constraints.

Main runs 20.344 + 24.704 = 45.048 process CPU seconds, max RSS 329336 KiB. Complete raw receipts and exact executed sources in downloadable archive, compact root-level solve counts and hashes committed. All eight source/control stages use exploratory analysis; 6 tuning roots and 16 fresh roots total in A/B, clustered outcomes, multiple comparisons, no independently calibrated sham-tail or prospective power gate. The reserved 610000..610063 seeds and ARG-03-N seal remain untouched by these scripts. Native BPDTrainer and TRMP reproduction remain outstanding.

**EvalMath: REDESIGN_OR_PILOT_ONLY.** Next meaningful experiment is source-sample-count and reuse scaling with 1/2/4/8 gradients and 2/4/8 independent targets, comparing a source-label prior to same-total-gradient target-only estimates, matched prior geometry, and independent target families such as nonbinary modular constraints. Tune source weight and update norm on development roots, include exact complete-system certificates, and preregister a meaningful margin versus random and target-only before opening confirmation. Avoid attributing this gradient-prior effect to BPD decomposition.
