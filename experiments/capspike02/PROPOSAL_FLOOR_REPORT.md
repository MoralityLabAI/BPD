# CAPSPIKE-02C: tiny proposal policies on synthetic modular witnesses

Parent experiment: CAPSPIKE-02B, pinned at fe0a83e5a88c8485938ac109da33d058162eab05. This is a CPU engineering/development pilot. No native BPD mechanism, general decoding advantage, confirmation release or capability lower bound is established.

## Design

The six scoring arms share a deterministic stable ranking, direct top-k witness check, and a single ordered information-set search limited to free weights 0, 1, 2. The 100 ms deadline includes feature extraction, sorting, direct verification and search, but excludes task generation, fitting and diagnostic AUROC. Late valid results do not count toward within-budget success. All successes pass the independent selected-column sum check. This is a new bounded solver, not a rerun of the complete 02B solver or its GPU timing.

There are 480 evaluation roots: 96 legacy structured roots, reconstructed using the pinned 02B generator and root identifiers, and 384 fresh public development roots (96 per regime). Each family has 12 roots at each n=48,64,96,128 and p=5,7. The fitted models use 128 separate labeled training roots per regime (64 each at n=48,64; p=5 only). Evaluation at p=7 and n=96,128 is out of those training settings. Each regime has a separate deterministic fit; generator identity is supplied. The legacy replay uses the new strong-regime fit. No protected roots were used.

Uniform C has independent uniform residues. Strong C uses background nonzero probability .72 and uniform nonzero residues, active probability .88 and a .36 conditional mixture toward residue 1. Weak C changes the active probabilities to .76 and .09. Paired C has uniform per-entry marginals for both classes; adjacent active rows share their residue with probability .4, otherwise independently draw. The paired-row structure is known to the feature designer. All targets are planted support sums; zero targets are rejected.

The two learned count features are standardized zero and one frequencies. A third feature is adjacent-row equality frequency. Logistic fits use 200 full-batch steps, fixed initialization and regularization; three or four learned scalars including the intercept. The intercept has no effect on ranking. Known-LLR uses generator probabilities and ignores b; for paired rows the per-pair equal/different ratios are .6+.4p and .6. The one-count rule has no fitted weights. The original heuristic uses target matches and nonzero overlap.

## Results

Aggregate over 96 independent task roots per family. Entries are verified successes within 100 ms; AUROC is diagnostic planted-support ranking, not witness validity.

| Family | Constant | Old heuristic | Ones | Known LLR | Linear counts | Linear pairs |
|---|---:|---:|---:|---:|---:|---:|
| Legacy strong | 0 | 3 | 96 | 96 | 96 | 96 |
| Uniform | 1 | 0 | 0 | 1 | 0 | 0 |
| Fresh strong | 1 | 13 | 96 | 96 | 96 | 96 |
| Weak | 0 | 0 | 19 | 23 | 24 | 24 |
| Paired | 0 | 0 | 0 | 96 | 0 | 96 |

| Family | Known LLR AUROC | Linear counts AUROC | Linear pairs AUROC | Linear pairs median ms |
|---|---:|---:|---:|---:|
| Legacy strong | .995906 | .995977 | .995963 | .3341 |
| Uniform | .500000 | .502926 | .504773 | 9.4226 |
| Fresh strong | .997706 | .997704 | .997771 | .3707 |
| Weak | .784165 | .783553 | .783103 | 9.1741 |
| Paired | .983114 | .497574 | .983067 | 1.2231 |

On legacy strong, direct top-k validates 53/96 (ones), 62/96 (LLR), 61/96 (linear counts), 59/96 (linear pairs). Median end-to-end CPU time for the three-parameter count arm is .3751 ms, with all 96 solved using bounded search. On fresh strong the corresponding top-k counts are 45,60,53,51. Paired LLR and linear pairs each have 10/96 direct successes; the remaining verified successes require search. Weak has no direct top-k successes. All arms and failures are retained; no late valid result occurred.

The strong regime's existing 67,841-parameter transformer is unnecessary to attain its reported solve count on these particular reconstructed roots. Three fitted scalars represent about 22,614 times fewer learned parameters, with substantial nonlearned feature and solver computation still required. The pair feature's success reflects a supplied sufficient statistic. A no-fit scorer also solves the paired cases. No matched same-host transformer latency experiment or smallest-network theorem is claimed.

## Replay and provenance

From this directory, Python 3.13.5, NumPy 2.3.5, Linux x86_64:

    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python proposal_floor.py --test
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python proposal_floor.py > receipt.json

Local self-test passed 32 deterministic planted fixtures plus ordered solves, invalid witness and AUROC controls. Full CPU run exited 0; 480 evaluation roots, 2,880 arm evaluations, 512 training roots. Source SHA-256: fb0e90bc5a30bd6cb9feada32e32dd53f5d6b7b16375f5013c154159c54ddfad. Evaluation root/task manifest SHA-256: bc79bde01e6248fe1efaf5a9d4512e5b071cd58fb449dd7896835a6a45be9854. Original full timing receipt SHA-256: bb2df24777d9dc154130b81e41d9ffbe223151950cc105d1db034dcfdc3bd145. It is supplied separately; exact timings naturally vary on replay. The repository holds a compact paired summary, SHA-256 8178f4c735583e8015c6f23b0851a91b072419ba13c61af492d48fa9a978fcdc. Each PSV cell is mean AUROC, direct-top-k 12-bit hex mask, within-budget hex mask, median direct-check microseconds, median total microseconds, valid-including-late hex mask. Bit i denotes root index i within the group. This preserves all paired success bits and group medians; full per-root times and fitted coefficients are in the separately supplied JSON.

Hosted CI and native/GPU experiments were not run. Paid API expenditure $0. No credentials, model weights or sealed BPD data. This is a descriptive solver pilot, not an intervention experiment; no mechanistic preflight outcome or confirmation authorization is asserted. Fit-seed variation, uncertainty and prospective confirmation remain outstanding. Timing arms were run in fixed order on one CPU host.

## Next decision

Prioritize learning or selecting features when the regime identity and row-pair structure are unavailable. Compare against analytical feature-selection, equal-information linear models, permutation-invariant pooling and direct solver routing. Test paired-row permutation, hidden mixtures and changes in signal strength with fresh independent roots. Measure feature acquisition and search costs together; retain simple analytical baselines and abstain when they win. A larger learned proposer is justified only after an equal-budget advantage on held-out structured distributions. Avoid spending further teacher RL on tasks solved by these supplied statistics.
