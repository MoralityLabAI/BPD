# BAE-CONFORMAL-01 · Can geometry choose the observer?

**Decision · retain the measured inversion, reject a universal geometry-only rule, and hold the empirical conformality claim.** At both caps, per-visit SAE has lower replay TV on Basil. Coupled codes have lower TV on the Qwen trajectories and on Inkling's B1+B2 replacement. But changing the readout alone can reverse an equal-byte ranking with identical dynamics and source. The native receipts contain no independently measured Jacobian spectra. Even the key Basil “centered” tail statistic was never measured in the cited analysis.

On synthetic development the frozen rule chose the TV winner in **4 of 8** scoreable cells. Suppressing distortion tied its hit count and reduced mean excess TV from **0.001598 to 0.000857**. Two shuffled cells were abstentions. There is no demonstrated incremental predictive value for this conformal term here. The sparse-versus-shared rate argument explains a possible mechanism and yields a testable forecast. It does not identify the cause in these checkpoints.

[Proofs and codec derivation](THEORY.md) · [Frozen forecasts](PREDICTIONS.md) · [Neon protocol](NEON.md) · [Replay](README.md) · [Pin manifest](sources.json)

## 1 · What is comparable

TV is half the L1 difference between full output distributions on the specified frozen continuation. Lower is better. Rates are per token trajectory. Shared trained weights and fixed metadata are separate costs. Scores here are published aggregates or deterministic arithmetic on them. No trajectories or historical cohorts were loaded. Numbers in brackets refer to keys in the [manifest](sources.json). The [aggregate extract](evidence.json) and [audit](audit.json) retain every cell.

| Evidence | Clock, training and intervention | Independent unit and limits |
|---|---|---|
| [Basil BAE-01](https://github.com/MoralityLabAI/BPD/blob/da63520fbf4af789da38ca18f725269663fd3712/mechinterp/bae01/VERDICT.md) [0,1,10–14] | Native diffusion P2 R5⁴ C7, noise initialization, prelude injection. Four internal visits within a diffusion step. Capture 0,10,21,31 of 32. Decode the four together, replay from visit 3 into the coda. | 120 scored roots, 144 items. Active answer tokens and steps repeated. Behavioral replay and oracle accuracy differ. |
| [Qwen BAE-03](https://github.com/MoralityLabAI/BPD/blob/a43a67314de04ad2c67d409cde6724f998d4907e/mechinterp/bpd/experiments/bae03/VERDICT.md) [2–5,16–23] | Autoregressive stock 24 visits with four distinct layers. Flat Q1 and nested Q2 have 44 visits and 30M-token post-training. Last token overwritten at four probes, then tail recomputed. | Lock SHA-256 04827d34… verified. Header 60 roots/120 plays describes generator. Runner [22, lines 498–545] takes a prefix. Each arm scored 36 roots/72 plays. Reuse across arms and budgets gives no extra roots. |
| [Inkling BAE-04](https://github.com/MoralityLabAI/BPD/blob/af1bc52525befd5f9c1ffbb593944d2d3b7f1ede/mechinterp/bpd/experiments/bae04_inky/VERDICT.md) [24–31] | Native three-pass P6 R12³ C6. Gated messages across resets, blockwise RMS-normalized attention mixtures. Stage 2 replaces the last-position outputs at 11 and 17 each pass. | 72 fit roots, 30 eval roots, two plays per root. Retrospective, exposed before freeze. B1+B2 are selected sites, not an unconstrained full-transition trace. |

**Controls on interpretation.** The [LSA calculus](https://github.com/MoralityLabAI/LoopedTransformers/blob/47c7b70d253388e5331cae42bef77bf92ffc7e34/docs/lsa_typed_architecture_calculus_v0.md) [R9] separates the dispatch word and sharing partition from the state, forcing and finite clock. Q1 and Q2 share physical probe roles 7,11,15,15 but have remaining horizons 24,16,12,8 versus 32,28,24,8. Stock ends at 11,10,9,8. Receipt [20] holds horizons fixed in three-fold CV on 27 common quads. Hybrid versus per-visit SAE NMSE is 0.03030/0.04588 and 0.03062/0.04536 at the first horizon, 0.01970/0.03308 and 0.03290/0.04849 at the second. No live TV there. PCA used 128 B in that CV. Stock versus transformed weights also changes exposure. Native pretraining, loopification, normalization, site width, diffusion, token selection, sample size, dictionary capacity and task are confounded. No architecture cause is identified.

An entire last-token overwrite can erase earlier patches in a causal, stateless suffix. In [22, lines 393–421] each later probe resets the last residual. With fixed prefix and no other downstream changes, only the final decoded replacement survives. This can reward encoding the last state from all visits without preserving the path. Check single-site continuations, carried registers and increments. No derivative may be inferred from that TV alone.

## 2 · A centering error changes the hypothesis

For root/sample $i$, visit $r$, channels $d$, separate $X_{ir}=\mu_r+E_{ir}$ using the across-sample visit mean. For each row $y$ subtract its own channel mean and compute $m_4/m_2^2-3$ across channels, then average rows. Raw uses $y=X$, dynamic uses $y=E$. Across-sample per-coordinate kurtosis is a third statistic. Exclude zero-variance rows and count them on new data. Historical small-denominator guards differ. Hoyer here means $(\sqrt d-\|y\|_1/\|y\|_2)/(\sqrt d-1)$ before row centering. Row-centering alone cannot remove a persistent outlier channel.

Compute effective rank from normalized squared singular values of column-centered data by exponentiating their entropy. Stack by horizontal concatenation with row identities intact. The common ratio below is the sum of visit ranks divided by **unbalanced** stack rank. Every rank is mean-subtracted, even when called “raw” in the rank field. Recomputed from rounded visit entries, so small differences from full precision are expected.

| Geometry rows | Raw excess range | Dynamic excess range | Visit rank range | Stack rank | Ratio | Visit means / residual variance |
|---|---:|---:|---:|---:|---:|---|
| Basil core, 2,304 | 740.92–782.08 | missing | 31.04–32.87 | 35.999 | 3.570 | ≤5.043% / ≥94.957% on balanced grid |
| Stock, 192 | 17.61–54.50 | 0.39–0.79 | 13.18–13.78 | 14.01 | 3.863 | 94.96% / 5.04% |
| Q1 primary, 192 | 16.92–112.07 | 0.36–1.74 | 8.74–13.52 | 10.84 | 3.942 | 82.76% / 17.24% |
| Q2 primary, 192 | 8.76–140.10 | 0.27–2.36 | 9.93–17.09 | 11.00 | 4.851 | 84.08% / 15.92% |
| Q1 alternate, 108 | 33.41–214.84 | 0.83–3.25 | 8.50–13.64 | 10.11 | 4.161 | 89.21% / 10.79% |
| Q2 alternate, 108 | 8.79–139.13 | 0.53–3.13 | 9.70–13.91 | 10.70 | 4.333 | 80.80% / 19.20% |
| Inkling B1, 144 | 128.20–275.90 | 1.15–2.00 | 13.40–16.90 | 20.177 | 2.237 | missing |
| Inkling B2, 144 | 25.25–588.18 | 3.06–27.33 | 12.54–17.28 | 17.128 | 2.480 | missing |
| Inkling pair, 144 | 114.57–329.78 | 2.41–8.97 | 14.95–18.61 | 20.867 | 2.428 | missing |

**Basil.** [Stage 1 source](https://github.com/MoralityLabAI/BPD/blob/da63520fbf4af789da38ca18f725269663fd3712/mechinterp/bae01/src/stage1_geometry.py) [11, lines 57–75, 130–157] computes excess directly on raw rows. Hoyer 0.550–0.554 is raw too. Both later cross-study descriptions overinterpret this as dynamic. The published 3.5608 uses the **balanced** denominator 36.093. Subtracting visit means for rank and scale balancing supplies no fourth moments. No aggregate uniquely recovers $\mu_r$, the centered kurtosis or the generalized singular values. The [one-hot example](THEORY.md) explains why.

**Variance repair.** Divide by total squared deviations from the grand vector mean. Qwen's numerator for the visit fraction is $N\sum_r\|\mu_r-\bar\mu\|^2$. Its complement includes content. Basil [11, lines 88–119] instead averages each token over step and visit. Its reported content fraction 0.02865 omits the 4×4 replication, giving 0.4584 after correction versus 1−0.54156 = 0.45844. Within-token diffusion, visit and interaction contribute 0.44801, 0.05042, 0.04314 of total. The visit term includes token-specific changes. Squared norm of the across-token average is at most average squared norm (Jensen), hence the global visit-mean fraction lies between zero and 0.050425 allowing rounding. This bound says nothing about a **common** channel spike shared across visits, removed by grand centering. The Qwen fractions likewise measure mean differences, not absolute mean energy.

The ratio may exceed the visit count through unequal trace and entropy. It is neither a compression multiplier nor a dynamical invariant. [THEORY.md §5](THEORY.md) replaces it prospectively with bounded, trace-balanced entropy reuse and a shuffle control. Historical balanced Qwen Grams are unavailable. Inkling B2 cosines 0.9342 and 0.1068 in [25, lines 214–218] use raw vectors despite a centering comment. Near orthogonality of samples cannot establish a rotating Jacobian.

## 3 · Behavioral and cost frontier

### Basil

| Bytes | Per-visit SAE TV | Dense TV | Coupled PCA TV | Root-paired Dense − SAE (marginal 95% CI) |
|---:|---:|---:|---:|---|
| 256 | 0.05516 | 0.09896 | 0.07292 | +0.04123 [0.03376, 0.04982] |
| 512 | 0.04834 | 0.05859 | 0.05478 | +0.01005 [0.00755, 0.01263] |

Root pairing and the descriptive TV summaries use different weighting. Preserve the paired result directly. Reported Holm values rounded to zero indicate limited print precision. At 512 B dense has better oracle accuracy (0.64583 vs 0.58333) and increment NMSE (0.26221 vs 0.29067). At 256 B unweighted BAE beats weighted on TV and increments at equal quoted FLOPs. SAE spends 67.11 encoder MFLOP against 2.23/4.72 for dense. Select SAE for replay TV under a wire-only cap, consider dense for oracle retention and cost. No single objective establishes computational equivalence. The historical statistical “conformal” coverage gate is separate from metric conformality.

### Qwen

Recomputed [locked receipt](https://github.com/MoralityLabAI/BPD/blob/a43a67314de04ad2c67d409cde6724f998d4907e/mechinterp/bpd/experiments/bae03/receipts/bae03_sct_fresh_confirm_receipt.json). Minimize TV, increment NMSE and encoder MFLOP. D is weighted dense, H is the standard hybrid. Folds, controls and alternative weights are not silently merged. Last column uses the paired TV family as reported.

| Arm / B | SAE TV | D TV | H TV | D / H increment NMSE | TV minimum incl. overweight | D dominates H at point? | Holm p |
|---|---:|---:|---:|---|---|---|---:|
| Stock 256 | .02013 | .01442 | .01496 | .00213 / .00245 | overweight .01366 | yes | 1 |
| Stock 512 | .02168 | .01257 | .01115 | .00173 / .00188 | H and overweight .01115 | no | .972 |
| Q1 256 | .07407 | .00841 | .00900 | .00830 / .00914 | overweight .00750 | yes | .618 |
| Q1 512 | .07585 | .00763 | .00637 | .00665 / .00722 | overweight .00623 | no | .810 |
| Q2 256 | .08602 | .01299 | .01376 | .00903 / .00958 | overweight .01273 | yes | 1 |
| Q2 512 | .08073 | .01130 | .01307 | .00698 / .00727 | D .01130 | yes | .486 |

D costs 1.0486/2.0972, H 9.1750/9.9615, SAE 8.3886 encoder MFLOP. D has 1.05M/2.10M parameters versus H 2.88M/3.67M and SAE 8.39M. [19,22] charge the hybrid plane projection and sparse analysis but omit at least the internal dense reconstruction needed to form its residual (another 0.7864/1.5729 MFLOP if charged once). Lookup, top-k, transfers and training differ. Treat the historical “iso-FLOP” comparison as nominal. The SAE/D TV ratio is 1.40–1.72 stock and 6.62–9.94 looped. Stock clean forced accuracy was 0.50 versus 1.00 on Q1/Q2. Faithfully preserving a wrong answer is possible.

**Contradiction resolved.** D point-dominates standard H four times. H wins TV twice at greater increment error and cost. D is on **five** point frontiers. At stock 256, trajectory PCA and its no-Gramian duplicate score .01423 TV and .00212 increment error at the same quoted 1.0486 MFLOP, dominating D. H is on two point frontiers. Overweight remains competitive on TV. No significant D/H TV result after the reported per-cell Holm correction. The receipt contrasts H with each competitor. They do not supply a direct adjusted test for every D/SAE pair.

The computed non-control point sets match all six stored lists, including ties. The stored broader “certified_global_frontier” lists retain D and H in all six. Membership cannot be read as a positive simultaneous dominance certificate. The runner uses per-root increments for that procedure and also prints pooled NMSE. Raw joint uncertainty is unavailable. Under [MAM-02 §7](https://github.com/MoralityLabAI/EvalMath/blob/dc5a0d28b731c2d25cfff02d5b08ec0062767577/docs/multivariate_assurance_maxima.md) [R15] leave those claims unresolved. Prefer PCA on stock 256 for comparable work, D on looped arms when computation matters, and inspect the overweight arm if TV alone matters. See [all point and dominated sets](audit.json).

**Control failure.** The shuffled Qwen hybrid permutes consistently, undoes the permutation, drops Gramian weighting and changes fit seed by 99. Even against no-Gramian the printed TVs differ in all six (Q1 256, .01326 vs .01608), contrary to the asserted equality. Inkling fits shuffled passes then applies them unpermuted without the same refinement. Neither isolates causal time dependence. The Qwen mean-VJP perturbation diagnostic is uninformative. All six archived development preflights [21] were blocked.

**Different outcome.** [Live Qwen 3A/3B](https://github.com/MoralityLabAI/BPD/blob/a43a67314de04ad2c67d409cde6724f998d4907e/mechinterp/bpd/experiments/bae03/receipts/bae03_wp3_live_interventions.json) [4] gives best single-site absolute logit error to SAE variants at both sites per arm. At k=8 the flat Positron flip rates are 95.0%/63.6% Q1/Q2 versus 25.0%/40.9% for the tied bidirectional cell, on 20/22 valid directions. These directions are not independent roots. This suite did not enforce the same wire comparison.

### Inkling · retrospective only

| B cap | Per-pass SAE TV | Weighted pair TV | Pair PCA TV | B2 code predicting B1 TV | Weighted − SAE, marginal root 95% CI |
|---:|---:|---:|---:|---:|---|
| 256 | .04066 | .03138 | .02441 | .02254 | −.00928 [−.01523, −.00357] |
| 512 | .04408 | .03395 | .02390 | .02195 | −.01013 [−.01691, −.00356] |

The [stage 2 receipt](https://github.com/MoralityLabAI/BPD/blob/af1bc52525befd5f9c1ffbb593944d2d3b7f1ede/mechinterp/bpd/experiments/bae04_inky/receipts/bae04_stage2_dense_bae_attres.json) retains **MIXED_OR_COMPETITIVE_UNDER_PREREGISTERED_GATE** twice despite the favorable paired differences (Holm .017328/.005776). Exclude clean B1 side information and partial ablations from complete pair comparisons. B2 with predicted B1 is the lowest point TV among the eligible rows. Predicting B1 costs an extra 2×6,912×k decoder FLOPs and a learned matrix missing from the active-only proxy cost.

Stage 1 compares prelude SAE .02566 to mixed-coda SAE .03770 at 256. That contrast changes site. Same-prelude PCA is .02258 (SAE minus PCA Holm .06356), and mixed-coda PCA .01711. Stage 3 tied Bi achieves .6213 recovery and 75% flips at k=8, ahead of VJP SAE .4785/46.7%, yet splice TV is worse (.06208 vs .04338). The swap adds a decoded delta to the **clean host**, uses a donor code, and equal k need not equal dose. It cannot certify lossy decompression. [Stage 3 source](https://github.com/MoralityLabAI/BPD/blob/af1bc52525befd5f9c1ffbb593944d2d3b7f1ede/mechinterp/bpd/experiments/bae04_inky/run_stage3_bibae_positron.py) [26, lines 343–365].

### Wire ledger

* Basil [12] has 4×16/32 uint16 and BF16 pairs or 128/256 BF16 values, hence 2,048/4,096 bits. The implementation rounds values and accounts for indices. This is a realizable layout, not evidence of a captured packet. The raw four-visit BF16 trajectory costs 16,384 B.
* Qwen [19,22,23] uses actual pack/unpack. Sparse uint16 carries two visit bits and 14 atom bits. Dense uses FP16. The locked split is 96+16 or 192+32 dense words plus indexed pairs, exactly 2,048/4,096 bits. All reported maxima agree.
* Inkling [25,28,30,31] verifies nominal buffers on dummy arrays and rounds live values. Stage 1 PCA uses 128/144 words (2,048/2,304 bits). Stage 2 joint dense, predicted B1 and stacked PCA cap rank at 144−1, hence 128/143 words (2,048/**2,288 bits**, 286 B at the upper cap). Per-pass PCA splits 43/43/42 or 86/85/85 and sparse splits 22/21/21 or 43/43/42 pairs, filling both caps. A 512 B buffer for joint dense would need 226 B padding. Its actual pair projection at 143 columns costs 3.954 MFLOP versus 7.078 nominal. These are equal ceilings, unequal active payloads. Stage 3 uses 3×42 FP16 = 252 B for tied models vs 256 B for flat and sparse, per trajectory, before any donor. No hidden index or side state is free in a prospective codec.

## 4 · CPU qualification and decision

The [fixed rule](PREDICTIONS.md) was committed at 3036475f6bac6dfc85dc12ad0111d4031d8899f1 before synthetic observer comparisons. Historical evidence including Inkling was already visible. Each synthetic family has 64 calibration, 352 fit and 64 evaluation trajectories. Four visits, width 96, full analytic ambient derivatives, fixed 16-logit head on the last visit. These are restricted reference codecs, a direct-rule diagnostic without native chart or bootstrap qualification. Separate new roots across splits, shared draws across scenarios and budgets. Raw values and all six arms are in [synthetic.json](synthetic.json).

| Fixture | Rule → TV winner at 256 | Rule → TV winner at 512 | Main observation |
|---|---|---|---|
| Smooth correlated | Dense → SCT .04038 | PCA → Dense .02169 | SAE .24138/.15940 |
| Sparse shocks | SAE → SAE .01502 | SAE → SAE .00718 | Median centered excess 39.89, concentration >.99 |
| Scale variation | C → Dense .04938 | C → C .02363 | C .05782 at 256. Radial coding has opportunity cost. |
| Changing stretch axes | SCT → SCT .03903 | SCT → Dense .02068 | Local defect log 3. Rotating cancellations tested separately. |
| Independently shuffled visits | UNKNOWN → Bi .12408 | UNKNOWN → Bi .09961 | Reuse still .817 vs .995 smooth. With 64 roots each centered Gram has rank at most 63. |

The analytic derivative is conditional on the drive. In particular the scale fixture uses one random gain per root across visits, with scalar identity derivative. Pure stepwise gain and product bounds have separate algebraic tests. Selection loss is mean TV above the point winner on the eight common eligible cells.

| Policy | Exact wins | Within .002 TV | Mean loss |
|---|---:|---:|---:|
| Full heuristic | 4 | 6 | .001598 |
| Fix defect to .21 | 4 | 7 | .000857 |
| Concentration and tail only | 2 | 5 | .001355 |
| Reuse only or always Dense | 3 | 4 | .043398 |
| Always PCA | 0 | 3 | .053266 |
| Always SAE | 2 | 2 | .133494 |

**Resolution gate.** [EvalMath strict report](preflight.json) gives NO_POSITIVE_PILOT_SIGNAL, exit 2. Smooth 256 development has 64 independent roots conditional on one fit, one matched-dose comparison run under a 12-comparison planning allowance, eight isotropic sham pairs per root. At 5% final-state displacement the mean SAE-minus-PCA TV is −.000937, despite PCA's natural-error advantage. The 95/95 sham maximum .033356 exceeds both .002 minimum and .005 target. Estimated 80% resolution at a hypothetical 128 roots is .03608, no finite planned sample clears this target. No held-out synthetic seal. Preserve the negative and stop scaling that contrast. No native pilot power follows.

**Independent differential check.** [probe.json](probe.json) uses two central-difference steps on 32 new four-dimensional roots after block RMS calibration on a disjoint 32. At the frozen 0.20 defect threshold all scale maps pass both charts, all diagonal stretches fail (1.09861), and every collapse abstains despite zero surviving spread. Coordinate cycling has defect 0 in physical units and 0.00582 under independently changed block weights. This changes the metric, distinct from the gauge test that transports it. Componentwise tanh is outside the band for 31/32 roots in each chart. Numerical step agreement is a diagnostic, without a certified derivative error bound. All four input directions are observed in these fixtures.

## 5 · Claim ledger and next discriminating measurement

| Claim | Evidence and disposition |
|---|---|
| Local band, metric transport, restricted composition and rate witnesses | Proved under stated assumptions. Numerical tests cover rank collapse, scale, rotation, gauge and noise. No formal proof claim. |
| Historical TV inversion | Reproduced from aggregate receipts at reported caps. Different sites, objectives and costs. |
| Heavy dynamic Basil residuals cause the inversion | Unidentified. Need new development-only centered residuals, dictionary concentration and equal-dose readout sensitivity. |
| Conformality alone implies preservation or selects a codec | Refuted by explicit counterexamples. The multivariate heuristic failed to improve the toy ablation. |
| Held-out architecture transfer | Untested. Forecast Dense at 256 and PCA at 512 for both Dory and Nanbeige. Low confidence within family. |

[Dory §2–3](https://arxiv.org/html/2611.03998v1) [R10] uses 16/40/16 paper layers versus 8/20/8 decoder blocks in LSA, a factor-of-two convention. Verify actual hooks. Its late introduction of looping, normalized boundaries and repeated input differ from [Nanbeige 4.2 §2](https://arxiv.org/html/2607.22083v1) [R11], trained from scratch with two stack passes and unshared KV. Neither radius control nor training history determines the derivative. The next useful evidence is a blind spectral and concentration measurement on fresh development roots followed by the frozen tournament. Compare the derivative ablation and the measured cost of acquiring geometry. [GAUGE-05](https://github.com/MoralityLabAI/BPD/blob/6352667aa22181283794f6631d0a584fad0ed58f/research/bpd_gauge_05/REPORT.md) [7] motivates separating coverage, conditional risk, confidence shrinkage and matched shams. No prior seal should be opened for this purpose.
