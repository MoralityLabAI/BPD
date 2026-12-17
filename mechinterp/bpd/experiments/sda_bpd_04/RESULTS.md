# SDA-BPD-04: continuous off-block compression frontier

**Development only.** Stacked on #197. One fresh 64-root cohort, nine nested regimes, sixteen arms, 64 clean unseen queries per regime: 36,864 queries per arm, 589,824 paired continuous losses. Frozen source committed before execution. No protected BPD roots, GPU, neural BPD, language model, archive module, or confirmation release.

## Reproduction

Node >=18, no dependencies: `node frontier.mjs > full_receipt.json`. The committed source blob 70121c5403b61d45c78abbb436a7a6081c5ceefe was fetched and executed in V8; reported evaluation runtime about 181 s in that environment, including all fitting and dense audit computations, excluding writes. This is a single execution, not an independent Node/CI replay. FRONTIER_RECEIPT.json contains per-root exact population risks, mean query errors, partitions and all primary planner inputs. Sixteen LOSSES shards preserve every paired query loss. PREFLIGHT_INPUT.json can be passed to upstream EvalMath skills/evalmath-mechinterp-power/scripts/preflight.py --strict. PLANNING_CROSSCHECK.json records independent arithmetic against the previously inspected planner formula; the upstream Python script itself was not executed in this turn. Both the heldout-unsealed condition and observed effect below descriptive negative-control floor block confirmation.

## Operator and resource contract

Dimension 32; unit-length symmetric random inputs, hence E[xx^T]=I/32. Each target matrix normalized to squared Frobenius norm 32, including local hidden orthogonal blocks, rank-two global components, overlapping block targets and unrestricted signed permutations. Error metric is mean squared L2 error on clean unseen inputs, normalized by the population target energy of one. Separate exact population risk is squared Frobenius matrix error / 32. The latter is an algebraic identity conditional on isotropic second moment, not a separate sample. Calibration labels independently replaced by random unit values at stated noise rate. Every architecture compresses the same fitted dense ridge map (ridge .04), not the teacher. Static calibration sample sizes 48,128,256; moving geometry uses 128 old examples and 96 current examples, fresh hidden blocks and global component after shift. All current weights derive from the same current fit in moving regime; frozen4 uses topology from old fit only. This tests batch re-estimation, not streaming online adaptation.

Greedy equal-size merges maximize symmetric squared coupling, first pairs, then quartets, then octets. Hybrid alternates three block projection/rank approximation steps (power iteration and deflation, approximate SVD); overlap_rank1 adds a learned disjoint pair matching to the quartets. Four negative controls permute residual columns before rank approximation and refit the same block mask. They have matched structural budgets but deliberately corrupt orientation; these are not calibrated placebo shams with matched physical intervention dose. Row_top4 selects four entries per row from the same estimated map. Fixed and learned butterfly arms are genuine four-stage products of 2x2 factors with bit strides 1,2,4,8, fitted to ridge matrix columns for ten shuffled basis sweeps using clipped SGD; their optimizer and training work differ from direct mask approximations. They are neither a universal switching network nor a test of all butterfly fitting methods. Oracle4 uses true generator quartets for diagnostic comparison; for permutation regime it falls back to fixed quartets, no meaningful quartet oracle.

Resource counts are logical persistent scalar/index words of an intended compact representation, not actual process memory, deployed kernels or wall-clock inference speed. The implementation materializes dense operators for the audit. Learned4: 128 values +32 order words =160. Learned8: 256+32=288. Rank2 hybrid: 128 block values +128 factor values +32 route words =288. Overlap_rank1: at most160 block/extra pair weights +64 routing +64 rank factors =288. Row_top4: 128 values +128 column indices =256. Four butterfly stages: 256 weights (+32 learned ordering if applicable). Dense 1024. Lowrank4: 256 factor values. Calibration ridge and routing computation require temporary dense state and are not charged against deployed logical state; all arms fit same samples, but fitting time is not equal. Claims of physical savings and speedup require compact kernels and separate profiling.

## Results

Mean continuous test error (lower is better; full 16-arm results in receipt):

| Regime | Dense | Learned4 | Learned8 | Rank2 hybrid | Overlap rank1 | Row top4 | Learned butterfly |
|---|---:|---:|---:|---:|---:|---:|---:|
| Local | .07132 | .01990 | .02932 | .04213 | .03622 | .02681 | .68752 |
| Rank2 .35 | .07335 | .12511 | .11521 | .03265 | .07030 | .12677 | .73105 |
| Rank2 .80 | .07512 | .59149 | .50212 | .07605 | .26672 | .49417 | .89058 |
| Overlap .35 | .07103 | .10562 | .08637 | .11018 | .07324 | .07060 | .70117 |
| Overlap .80 | .07975 | .30060 | .21831 | .25027 | .17058 | .10664 | .77041 |
| Scarce/noisy | .67377 | .77477 | .75554 | .51574 | .61625 | .77751 | .93549 |
| Ample | .03702 | .59099 | .49488 | .05335 | .24836 | .48314 | .89236 |
| Moving | .10399 | .13371 | .12715 | .04866 | .08176 | .14090 | .73212 |
| Permutation | .07253 | .32750 | .20384 | .24743 | .05109 | .03807 | .75972 |
| Mean | .13976 | .32997 | .28141 | .15294 | .17939 | .25162 | .78894 |

Primary raw contrast across all nine equally weighted regimes: learned8 error minus rank2_hybrid error +.12847655, root SD .01541901, 64/64 positive; pooled relative reduction 45.65%. Hybrid at the same 288-word budget as learned8 and 3.56x fewer logical words than dense. Dense remains slightly better pooled (.13976 vs .15294). At strong rank-two global component, rank2 hybrid approaches dense and reduces learned8 error by 84.85%. Scarce/noisy regularization helps hybrid over dense; with ample samples dense is better. Pure local learned4 needs fewer words and generalizes better than hybrid. Row-top4 beats dense on permutation and weak overlap but is poor on strong low-rank; strong overlap dense best among these arms, row-top4 best among compact arms. Fixed/learned butterfly trainability poor under tested recipe; no universal butterfly impossibility. All failed arms preserved.

Moving regime frozen4 .71761 vs adaptive learned4 .13371 (81.37% lower error) with identical post-shift fit; rank2 hybrid .04866. This supports learning geometry anew when enough observations become available, not tracking geometry at token time.

Exact population error lower bound for block masks checked on all 576 root-regime combinations for learned4 and learned8; zero violations to 1e-10. For a mask M and supported B:
||A-B||_F^2 = ||A - M(A)||_F^2 + ||M(A)-B||_F^2.
This follows by entrywise disjoint support; it certifies the fixed-mask optimum, not the greedy partition's global optimality. Average learned4 off-block energy in strong rank-two regime .57557, learned8 .47728; measured exact risks .58869 and .49913. Hybrid can beat either bound by representing off-block mass. Oracle generator quartets are not optimal for strong overlapping interactions: learned4 off-block .28153 vs generating-local-partition .43214.

## Scientific gate

Planning transform fixed in source before scoring: mean across regimes of 1/(1+NMSE). Hybrid vs learned8 +.07717084, root SD .00764016, 64/64 positive. Scientific floor .03, target .08. Four corrupted-orientation controls against learned8 give maximum absolute root effect .11103517. Max-order-statistic 95/95 coverage for independent root draws = 1-.95^64=.96247586. The controls deliberately damage residual orientation, so this is a conservative descriptive control magnitude, not a validated causal sham-noise floor. Applying EvalMath's planning formulas gives REDESIGN_OR_PILOT_ONLY: unsealed heldout; target and observed mean below descriptive floor; confirmation underpowered/undefined at hypothetical target. Approximate detectable effect .11371, not an actionable power estimate. Upstream strict Python execution and independent CI replay pending. No confirmation roots released. Continuous loss avoids the binary ceiling from SDA03. This remains synthetic development evidence; no native-model causal claim.

## Next: SDA-BPD-05 adaptive compactification policy

The observed winners depend on source geometry. Train a budget-constrained architecture selector on training-root-only validation losses. Expose only observable fitted-map features (off-block energy fractions, residual spectral concentration, sample count, estimated noise, change in previous route); never teacher topology or clean test error. Candidates: learned4, learned8, block4+rank2, overlap+rank1, row-top4, lowrank4, plus a charged dense fallback in a separate budget. Use a fixed training/validation split per world and held-out generator families for evaluation; report selector regret against equal-budget retrospective oracle, strongest single fixed compact arm, and selection/calibration compute. Train/test thresholds prospectively. Compare exact support-energy proxy, validation-only ranking, and learned meta-selector. Add truly compact runtime with measured memory and throughput if a candidate wins. No integration of failed archive drift policy; no change to DataGoblin pretraining.
