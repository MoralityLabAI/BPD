# LDT-COMP-13: state-dependent recurrent budget allocation

Development-only synthetic experiments, following LDT12 (PR #196). No sealed BPD confirmation cohort opened. All architectures are new small CPU-trained surrogates; there is no DataGoblin or native BPD checkpoint intervention.

## Contract

A uniformly distributed latent assignment has a prefix gate followed by a tail. An observed prefix can make further computation useless or valuable. Terminal C/D gain is +A or -B; D pays zero. Each additional observed bit costs c and each head call costs 0.5. Candidate macro lengths are 1,2,4,8,16, clipped to remaining bits. Dynamic programming uses the true conditional terminal value and adaptive continuation values; ten independent scalar-recursive tiny oracle checks per panel agree with the vector implementation. All oracle schedules agree with enumerated assignment utility.

The initial-only oracle selects the optimal fixed observation depth per world (one head call). Its learned counterpart predicts the depth value from the initial descriptor. Raw recurrent controller: 5,862-parameter GRU; structured controller: 2,822-parameter MLP receiving generator-aware sufficient prefix features (known gate predicate, observed bit counts/parity, remaining depth). Initial predictor: 813 parameters. AdamW on 64 sampled assignments per training root per seed; exact conditional probabilities and macro action advantages serve as supervision. Primary scheduling comparisons use a common exact terminal readout. Secondary learned-readout arms use each controller's own classifier. Oracle_1 is a one-step receding policy using optimal macro-continuation labels, not the optimal one-step-only Bellman policy.

Four schedule shams per controller and root/seed permute the actual terminal depths and head-call counts among assignments. They preserve marginal loop and head counts exactly. This is an offline schedule control, not a hidden-state intervention. Full sequence model readouts are cached for all arms; declared loop/head costs are charged, actual scheduling latency and structured feature computation are not measured.

## Panel A

Train 72 roots, dev 24, deeper pilot 64; seeds 41,42, ten epochs. Mixed gated parity and majority, with a compositional tail mechanism absent from training. All roots are public development data. Structured macro net 7.64474 versus exact initial-only oracle 7.72594, best aggregate matched sham 6.81038, adaptive oracle 8.36995. Raw macro net 4.28513. The structured controller allocates 0.40495 versus 1.79004 observations to easy/hard branches; raw GRU allocates 2.78062 versus 2.77994. The learned structured terminal readout gives only 5.53243.

## Panel B: controlled redesign after panel A

Train 96 roots, dev 24, deeper pilot 64; seeds 51,52, 18 epochs. Gate parity is determined by one or two observed bits; the hard branch has probability 1/2 and requires parity of T remaining bits. Gate polarity, easy outcome, loop cost and payoff-to-cost ratios vary, including unprofitable control regimes. Payoff magnitudes symmetric A=B. Let base=A/2 for easy positive, zero for easy negative. At any strict prefix, expected best terminal utility remains base. The best fixed-depth oracle equals base-h+max(0,A/4-c(g+T)). A feasible adaptive plan reads the g gate bits in one macro, stops if easy, otherwise reads all T tail bits in one macro. Its net value is base+A/4-c(g+T/2)-2.5h. Its advantage over immediate action is A/4-c(g+T/2)-1.5h; relative to always reading all bits the advantage is cT/2-1.5h. Both closed fixed formula and feasible adaptive lower bound checked on 184 generated worlds. This is a constructive structural control, not a novel general-purpose theorem or a blind confirmation experiment.

| Pilot arm | Net utility | Observation loops | Head calls |
|---|---:|---:|---:|
| Initial learned | 13.517578 | 3.039062 | 1 |
| Initial oracle | 17.792969 | 3.281250 | 1 |
| Raw GRU macro | 9.034334 | 10.435665 | 11.187168 |
| Structured one-step | 20.195629 | 4.569679 | 5.569679 |
| Structured macro | 21.443298 | 4.574188 | 3.064087 |
| Best aggregate structured sham | 14.291992 | 4.574188 | 3.064087 |
| Adaptive oracle | 22.523438 | 4.789062 | 2.195312 |

Structured macro with learned terminal readout attains the same utility as oracle-readout structured macro in B. Raw GRU with learned readout has net -7.609999. The structured macro chooses 1.460876 easy-branch and 7.6875 hard-branch loops. Versus the fixed-depth oracle, it wins 48 roots, ties 13, loses 3 after seed averaging. All 21 arms are retained in summary.json.

## Resolution and limitations

Primary planning effect: structured macro utility minus the strongest of the fixed-depth oracle and four matched schedule controls, divided by max(A,B) per root/seed, then averaged across seeds within each root. Sham variation: within-root pairwise differences among the four schedule-permutation controls. No independence assertion about model roots or confirmation seal; the two model seeds share data and test worlds. Scientific floor 5%, hypothetical target 10%, four comparisons and 128 hypothetical confirmation units; these are planning parameters. Local replay of the EvalMath preflight algorithm (prior LDT12 copy, not certified byte-identical to current upstream) returned strict exit 2 for both panels.

| Panel | Mean normalized primary effect | 95/95 upper sham estimate | Decision |
|---|---:|---:|---|
| A | -0.00629689 | 0.04701126 | REDESIGN_OR_PILOT_ONLY |
| B | +0.04322160 | 0.03515625 | REDESIGN_OR_PILOT_ONLY |

Panel B's normalized advantage over the best per-root/per-seed matched sham alone is 0.08585930. Its primary effect remains below the scientific floor. The 95/95 estimates are conditional planning summaries under independence assumptions that were not certified. The gate blocks confirmation. No physical mechanism, speedup, or model-family transfer claim.

## Replay

Python 3, NumPy and PyTorch (executed with CPU PyTorch 2.10.0 and NumPy 2.3.5). From this directory:
```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python experiment.py --out /tmp/ldt13_A.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python controlled.py --out /tmp/ldt13_B.json
python analyze.py /tmp/ldt13_A.json --out /tmp/ldt13_A_preflight.json
python analyze.py /tmp/ldt13_B.json --out /tmp/ldt13_B_preflight.json
```
Run the EvalMath mechanistic-resolution preflight on these inputs with --strict. Git blobs of all three scripts were matched to the locally executed source. Summary includes rounded per-arm aggregate values, local receipt SHA-256s and gate outputs. Full per-root/seed receipts, preflight inputs and original logs are regenerated or retained separately; they are not in this PR. Runtime timings are not part of the scientific evidence.

Next candidate: replace generator-provided gate features with a compact learned state readout, train gate-identification and future-value heads jointly, evaluate on novel task grammars, and charge actual feature and controller execution cost. Keep an exact root-only fixed policy and root-matched shams. No release of prior sealed cohorts.
