# SDA-BPD-06: validation-budgeted architecture racing

Development only. Stacked on #200. Eight independent meta-selector fits, 16 training roots and eight distinct development evaluation roots per fit (128 training, 64 development). Four families per partition, balanced within fit; the independent inferential unit for a learned meta-selector comparison is the fit plus its nested evaluation roots, n=8. No confirmation release, old protected roots, native BPD/LLM claims or paid compute.

## Reproduction and artifacts

Node >=18, no dependencies: `node racing.mjs > full_receipt.json`. Source blob ef1c30b2676944374891e3ab2b9b1d7d200c67cf frozen before scoring, derived from SDA05 blob ed82ba381f65d2bd74ac83ffe43742e31f2d9900. Fetched committed source and executed in V8; elapsed 34.5 s in that environment excluding commits, including timing sweep. RACING_RECEIPT.json stores all train features and validation targets, eight fits and their four shuffled controls each, development features/rankings, measured work, audit and selected errors, and scaling benchmark. Eight PAIRED shards store per-query validation and test losses for all audit candidates and operational policies: 28,672 audit clean query losses, 53,248 operational clean query losses (some duplicate the same candidate by design), 10,752 audit validation losses and 44,544 operational validation observations. Train target means and features preserved; per-example training validation losses regenerated from source. Policy observations not independent of the matching query or root. Summary audit: 128 unique train and 64 unique dev IDs, no budget violations for compact selections, no operational/audit mean-error discrepancies, no independent-fit primary-effect discrepancies. Independent Node/CI replay pending.

## Design

D=32; six compact candidates from one shared calibrated ridge map (block4, block8, block4+rank2, overlap+rank1, row4, lowrank4). Prior training generator families local/rank2/overlap/permutation; fresh evaluation mixtures rank4-local/overlap-rank2/permutation-rank3/heavy-dense-tail, with 16 roots each. These are new structured mixtures, not arbitrary unseen domains. Per root 48/96/192 calibration samples, noise .05/.20/.35, 24 noisy validation samples, 64 clean unseen test samples. Each training target is the mean bounded validation score, with per-query loss transform l/(1+l). Eight features use calibration only: sample count, residual, off-block energies, top-four row energy, diagonal fraction and max row fraction, plus bias. No true family, noise, teacher or clean test outcomes in decisions. The prepared feature calculation does not fit an extra low-rank model. Eight separate ridge meta fits each use 16 training roots; within fit, fixed top-two ranking uses mean training validation score. Four controls per fit permute training target vectors among calibration feature vectors. The random shortlist is fixed from a root-local seed. All policies evaluate the same validation prefix where applicable.

Each operational policy has a fresh lazy factory: it builds only requested candidates, and caches only candidates built on its own path. Dense ridge, route and features prepared once for all policies; audit separately builds all seven candidates after selection. Candidate fit work (rank component counts, not exact FLOPs), validation counts and leading MACs, and coarse host timing are measured on each operational path. No use of retrospective audit losses for operational selection. Timing excludes common preparation and final clean test, and the learned ranking dot-products are outside the measured per-policy decision timer. Full/fixed baselines could skip some common feature calculations in a specialized implementation. Common preparation timing means 41.266 ms (includes generator and sampling as well as ridge), 1.547 ms route, 8.547 ms feature step. Adding these shared measurements to both paths gives illustrative total means 62.250 and 81.109 ms; not independently timed end-to-end runs. Randomized order across roots for main methods, controls run afterward. Date.now coarse timer; no target hardware claim.

Full menu uses 144 candidate-query observations; full8 uses 48. Fixed/random/learned top2 use 48, successive halving uses 3*8 then 2*12 =48, selecting finalists from eight samples; heuristic elimination not certified. Confidence arm uses three predeclared paired looks at 8,16,24 queries, two-sided Hoeffding bound sqrt(2 ln(2*3/.05)/n) for paired bounded differences in [-1,1], conditional on calibration-only shortlist and i.i.d. validation draws. Certificate only concerns expected bounded noisy-validation loss between two candidates; does not cover clean risk, omitted arms or deployment shift. At cap report uncertified. Dense escape evaluates same 24 noisy queries on dense, picks dense if bounded validation advantage >.03. Dense is outside the compact cap. All methods charged common 64-word selector reservation, even fixed/full which do not need learned coefficients, for comparable conservative accounting. Actual Float64/Uint16 typed-array payload plus 512 reserved bytes; headers, calibration buffers, object overhead and process RAM excluded. Dense fallback max 1088 words, separate variable-budget diagnostic. Audit dense and same-menu retrospective oracle are not available as policy labels.

## Results

| Policy | Clean NMSE | Compact regret | Candidates | Validation obs | Mean decision ms |
|---|---:|---:|---:|---:|---:|
| Fixed | .35489 | .05493 | 1 | 0 | 6.66 |
| Full | .30810 | .00815 | 6 | 144 | 29.75 |
| Full8 | .31991 | .01996 | 6 | 48 | 28.61 |
| Fixed2 | .34315 | .04319 | 2 | 48 | 8.66 |
| Random2 | .34931 | .04935 | 2 | 48 | 10.81 |
| Learned2 | .32393 | .02397 | 2 | 48 | 10.89 |
| Learned3 halving | .32006 | .02010 | 3 | 48 | 14.20 |
| Learned2 bound | .32393 | .02397 | 2 | 48 | 11.06 |
| Learned2 dense escape | .21599 | -.08397 | 3 | 72 | 12.45 |
| Shuffled fit0 | .34884 | .04888 | 2 | 48 | 9.27 |
| Shuffled fit1 | .35275 | .05280 | 2 | 48 | 8.31 |
| Shuffled fit2 | .33978 | .03983 | 2 | 48 | 8.42 |
| Shuffled fit3 | .34811 | .04815 | 2 | 48 | 9.02 |

Compact oracle clean error 0.29995745; all-dense diagnostic 0.23710861. Regret is relative to the six-compact-architecture test-selected oracle, so a negative dense-escape regret does not mean exceeding a larger-budget oracle. Learned2 relative to full: gap .01582623, 2 vs 6 constructed, 48 vs 144 observations, 4.40625 vs 13 factor components, 9696 vs 29952 leading validation MACs, 10.89 vs 29.75 ms post-preparation decision time. The frozen descriptive gate (gap <= .02, <=72 validation observations, <=3 candidates) passes. Not an equivalence/noninferiority test. 50/64 roots have gap <= .02, three of eight fit clusters have mean gap > .02, and family mean gaps rank4-local .03264, overlap-rank2 .03007, permutation-rank3 0, heavy-dense-tail .00060. The two low-rank mixture families exceed the margin. Full8 at equal observation count yields slightly lower error but must construct every candidate. Learned3 halving similarly reaches .32006 using half the candidate builds of full8; exploratory diagnostic. Formal paired Hoeffding stopping certifies 0/64 before or at cap; no saved observations. It is not a validated confidence-based accelerator.

Dense escape selected 35/64 (54.69%); 745.5 mean words and 1088 max vs hard compact budget 352. Mean charged payload 5820 bytes, validation 34272 MACs; more validation arithmetic than full compact despite fewer observations. No claim that escape meets the compact cap. Common dense ridge is already materialized for selection, so the measured escape construction cost is not a cost of obtaining dense state from a purely sparse online algorithm.

## Scaling smoke

Equivalent synthetic block4+rank2 and materialized dense operator, one realization per d, 16 unit inputs, independent dense reconstruction parity <= 1e-10 (observed <4e-16), warmed, five paired alternating-order hot repeats, coarse Date.now. Dense and packed execute same numerical map; no approximation tradeoff in this test. Packed byte count 66*d and dense 8*d^2, leading MACs 8*d vs d^2. Includes routing uint16 indices, excludes header and output/input buffers. Per-query timings not native C++/CUDA nor general end-to-end speed.

| d | Packed bytes | Dense bytes | Packed us | Dense us | Ratio |
|---:|---:|---:|---:|---:|---:|
| 32 | 2112 | 8192 | 23.9258 | 68.3594 | 2.86 |
| 64 | 4224 | 32768 | 39.0625 | 255.8594 | 6.55 |
| 128 | 8448 | 131072 | 70.3125 | 1007.8125 | 14.33 |
| 256 | 16896 | 524288 | 140.625 | 4203.125 | 29.89 |

Timings from V8 host, no independent hardware repetitions. One buffer payload ratio does not measure process RSS. Only operator application scaling measured; no d>32 architecture-selection quality or calibration cost scaling.

## Gate

Registered primary bounded clean-loss reduction learned2 vs training-fixed2, same two-candidate 48-observation budget: +.00814386 (mean over eight independent fit clusters; 7 positive, 1 negative, SD .00856402), scientific floor .02, hypothetical target .05. Observed worst shuffled-fit control .01743777; with eight independent clusters the max-order-statistic coverage of 95th percentile is only 1-.95^8=.33658, so no 95/95 tolerance bound. The observed effect does not clear even the scientific floor. PREFLIGHT_INPUT.json contains exact recorded decimal cluster effects; PLANNING_CROSSCHECK.json independently computes upstream EvalMath formula (strict upstream Python not executed). REDESIGN_OR_PILOT_ONLY due unsealed heldout, uncalibrated sham quantile and effect below floor. Conditional approximate planning numbers are not authorization. The descriptive operational cost gate is distinct from the learned causal primary gate. No confirmation release.

## Next SDA-BPD-07

Build native packed operator kernels and source-safe online update for block+lowrank. First implement a NumPy/C++ CPU reference plus matched dense BLAS and sparse-plus-lowrank kernels; parity against dense at d32..1024, batch sizes, threading, warm/cold caches, actual process RSS, hardware/runtime provenance. Separate calibration, update, validation and read costs. Add a genuinely sparse online fitting path that avoids the dense ridge workspace. For selector, predeclare family-wise tail-risk budget, use paired variance-adaptive or empirical-Bernstein stopping with valid optional-stopping/union control, compare inexpensive fixed shortlist and full8; calibrate independent training-fit clusters before confirmation. Dense escape threshold tuned on fresh training/validation only, report hard max and average budgets separately, include amortization horizon and fallback rate. Freeze fresh dev source families and effect/regret floors; no native LM or DataGoblin pretraining change before kernel and validation gates. Retain all negative controls.
