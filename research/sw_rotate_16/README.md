# SW-ROTATE-16 | Reachable-state Bellman teacher

**REDESIGN_OR_PILOT_ONLY.** Parent SW-ROTATE-15 d14d226470d561026ba6447a18a8531821c518fc. Registration dbc35d92d63fb249c20d3c975d89839536941590; frozen runner deea9a96f09a98893f30964366a42ab2bfa0b837. CPU synthetic development only. The 12-bit tiny roster and six-query horizon were chosen prospectively for exact finite lookahead; results do not establish the value of planning in the prior 48-bit/16-query setting.

## Protocol and outcomes

64 new development, 64 separate calibration, and 8 separate audit procedural families. Six real queries of 16 fresh physical samples each, common physical batches across arms. Posterior on 16 signed hypotheses; 10 query choices and 17 count outcomes. V is variance; VR uses variance then exact one-step reward; B2/B3 switch to exact Bellman for last two/three rounds. V1/V2 alter V tie ordering. Decoder and physical dose are common. All B3 and VR runs share the first three observations. Unnormalized Bellman recursion is homogeneous in posterior likelihood weights; no beam pruning, no posterior compression, no symmetry reduction. Expected action selection uses float64 and 1e-12 normalized-score tie tolerance.

| Policy | Development reward | Calibration reward |
|---|---:|---:|
| V | 75.78125% | 76.953125% |
| V1 | 78.7109375% | 71.6796875% |
| V2 | 80.46875% | 75.1953125% |
| VR | 75.1953125% | 75.78125% |
| B2 | 73.4375% | 76.3671875% |
| B3 | 74.0234375% | 76.953125% |

Primary B3-VR -1.171875 pp (3 wins, 56 ties, 5 losses); calibration +1.171875 pp. Other registered realized contrasts B2-VR -1.7578125 pp, B3-B2 +0.5859375 pp, B3-V -1.7578125 pp, VR-V -0.5859375 pp, B2-V -2.34375 pp. Observed final posterior expected rewards on the dev trajectories: V 0.7752850696861932, VR 0.7778451364751505, B2 0.7800802342281845, B3 0.7828266311305005. Realized reward is the primary outcome; conditional values and descriptive outcomes are not interchangeable.

## Exact reachable-state labels

615 distinct within-family teacher states in the dev/cal receipts (299 dev, 316 cal; plus separate audit). Full posterior, history, horizon, all action values, teacher/variance/immediate-reward queries and regrets preserved. Repeated branches and prefixes are not independent units. All labels are development/calibration exposed, not a held-out or released training split.

| Remaining horizon | Mean V first-action regret dev (pp) | Cal (pp) | Dev positive roots |
|---|---:|---:|---:|
| 3 | 0.18952385 | 0.36926830 | 35/64 |
| 2 | 0.21308448 | 0.44256865 | 34/64 |
| 1 | 0.42030840 | 0.74998737 | 21/64 |

First-action regret assumes optimal continuation; it is not full policy regret. Dev maximum V final-round regret 8.60139836 pp. Immediate-reward first-action regret at h2 averaged only 0.00389053 pp on dev, but this does not evaluate a whole greedy policy.

At the common h3 state the old eight-scenario beam is audited against exact optimal values and exact V-continuation values. Average dev restriction loss 0.0133562 pp, continuation-plus-threshold component 0.0659260 pp, signed sampling component 0.1495327 pp, total sampled action regret 0.2288149 pp. Mean absolute Monte Carlo estimate error 1.9316230 pp (cal 2.3275383 pp), substantially larger than the average action regret. Exact-continuation and sampled decisions differ 16/64 dev, 19/64 cal. The signed decomposition is an identity on exposed states, not evidence of separately randomized causal components. The continuation component combines threshold and continuation bias.

One h3 label evaluates 4,913,000 h1 query/count terms. Logical exact tail controller charge B3 4,942,070, B2 29,070, VR 170. Shared counterfactual label computations may be reused within a family; counters charge each controller as if its own labels were computed. Excludes physical count generation, variance arithmetic and other overhead. No wall-clock/FLOP-equivalence claim.

## Post-registration exact conditional tail-value diagnostic

After the registered experiment completed, tail_value_audit.cjs evaluated V and VR over the full remaining count tree on the 128 common V posteriors at round three. B2's conditional value is the exact optimal two-step continuation following V's first action, already in the h3 teacher vector. B3's value is the exact optimum. All nested value inequalities and prior V-continuation receipts checked.

| Conditional expected reward | Development | Calibration |
|---|---:|---:|
| V | 0.7609494585528359 | 0.7488567243370365 |
| VR | 0.7671306222120613 | 0.756545648648699 |
| B2 | 0.76980485013506 | 0.760598658914558 |
| B3 | 0.7717000886812473 | 0.7642913418659067 |

Exact B3-VR mean +0.45694665 pp dev, +0.77456932 pp cal; maximum 2.94085429 pp in each cohort. B3-V mean +1.07506301 pp dev and +1.54346175 pp cal. This is model-conditional expected value on the exposed, shared posteriors. No independent roots added, no new registered primary, no gate change. It gives the full achievable three-step tail headroom in this finite model at these states (up to numerical ties), not a six-query global optimum or a general population bound.

## Audits and gate

All 3 prior h3 exact values match the pinned SW15 prior calculation to 1e-10 with full first-query enumeration. 80 h1 and 80 h2 action values checked against normalized enumeration (231,200 normalized terminal count terms); 768 full-likelihood posterior coordinates and 288 audit physical counts checked. Every real count was also checked by an independent parity-count implementation in the frozen runner. These are numerical finite checks, not a formal proof.

Strict EvalMath preflight locally executed in Python 3.13.5 on byte-verified upstream source blob 0ff062f76f5534d9f18425f986ae3e750397f50c and pilot blob 005ebb7de5c27f7fb070ecdc2b7e945c672742dd; exit 2. Primary effect -0.01171875; science floor 0.08; target 0.15; conservative reward grid 1/16. Observed worst dev and external 64-root cal absolute V tie-order shams both 0.75. V shams are a conservative proxy for VR acquisition variation, not a matched sham of the full teacher. The rootwise max/order-statistic tolerance is nominal 95/95 only conditional on independence, which is unaudited. It is not an estimate of uncertainty on the mean. At hypothetical n64, approximate resolvable effect 0.8094989324107127, required size undefined because target below variation floor. Eight registered comparisons, all executed, no sealed readout or learned/native causal mechanism. Training remains gated.

## Replay

Full 128 dev/cal families and 8 audit families regenerated byte-identically with the frozen library in connector V8; summary and pilot rebuilt byte-identically; separate exposed-data tail diagnostic replay byte-identical. All source, receipt and result files locked by SHA256SUMS and checked against final remote tree. Strict Python preflight ran locally; standalone Node.js, cross-host replay and hosted CI remain unverified. No GPU/paid compute or trained model, no confirmation or protected data.

Run node verify.cjs to check manifests and aggregation; node verify.cjs --replay to regenerate all families, audit and tail diagnostic. Run python preflight.py --pilot pilot.json --strict --out /tmp/sw_rotate_16_preflight.json (expected exit 2); compare PREFLIGHT.json.

## Next unresolved decision

SW-ROTATE-17 should measure early acquisition headroom, using exact expected policy value under the supplied model rather than relying on one realized terminal reward per root. Freeze a separate expected-value estimand and calibration contract; use exact three-query values on fresh posterior states after 0/1/2 observations, and compare short Bellman switching against V and VR with symmetry-aware caching of likelihood histories. Distinguish early acquisition from late exploitation; use strong prior-aware controls and exact replay. Gate learned distillation on meaningful achievable expected reward or verified compute saving, with a fresh fit/readout split. Preserve SW16 negative realized primary and its post-registration diagnostic scope.
