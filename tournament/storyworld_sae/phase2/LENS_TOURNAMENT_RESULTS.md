# TRN-07: observation and actuation tournament results

[Implementation and CPU tournament](https://github.com/MoralityLabAI/BPD/actions/runs/47531599832), source 777f5f83a13f14a23cea5651e80ebcfe8c0312c6, artifact 15937612179. All four implementation workflows passed. [Machine-readable summary](LENS_TOURNAMENT_RESULTS.json) includes all 22 arms, capacities, accuracy and NLL, output geometry diagnostics, held-out native effect results, and preflight. The independent archive audit is recorded below.

## Experiment

The exact TRN05 structured teacher checkpoint is reused; no teacher or BPD factor refit. The 24 map-label roots, 32 additional training roots, 24 seen-graph evaluation roots, 24 withheld-renaming-graph evaluation roots and 12 independent native-effect evaluation roots are separate. The withheld graph changes variable names within a known grammar; the teacher was trained on all graph variants. All 96 discovery panels and 48 effect-evaluation panels pass actual source edit qualification at L2 .05. Full native centered-logit effects are independently replayed. The signed source panels provide 384 discovery and 192 fresh effect rows. Map selection and all 88 trained fits freeze before evaluation.

Fixed rank four. Two paired seeds (111/112), two nested incremental label budgets (8/32), 240 AdamW updates, batch 32, correction-radius cap 2. All arms receive the same 24 discovery label roots plus their incremental budget, the same auxiliary effect targets and source captures. Stored trainable parameter counts range from 2,584 to 2,611 around target 2,587; the primary joint-BPD and random-source learned-output pair has identical counts and widths. Learned charts include redundant ambient gauge; descriptor columns may have zero support. Parameter counts are stored scalars, not independent degrees of freedom. Raw-only and descriptor-removal arms omit those feature blocks. Different widths and correction geometries are explicit experimental design differences.

## Exact intermediate token accuracy (%)

Each population has 96 prompts, three visits, two lens seeds, and 24 independent generator contexts. Means are root-balanced. Sorting this descriptive table by withheld +32 accuracy does not select a scientific winner.

| Arm | Seen +8 | Seen +32 | Withheld +8 | Withheld +32 | Withheld +32 NLL |
|---|---:|---:|---:|---:|---:|
| pca__dense | 58.3333 | 73.9583 | 49.8264 | 77.6042 | 0.72138 |
| joint_bpd__dense | 61.4583 | 76.2153 | 51.7361 | 76.9097 | 0.66757 |
| raw__dense | 56.7708 | 77.0833 | 46.7014 | 76.9097 | 0.67902 |
| joint_random_source__dense | 61.4583 | 76.2153 | 50.5208 | 76.2153 | 0.72559 |
| random_1__learned | 54.8611 | 65.6250 | 49.1319 | 63.5417 | 1.04969 |
| random_0__learned | 56.7708 | 64.4097 | 48.2639 | 63.1944 | 1.08845 |
| joint_random_source__learned | 54.6875 | 63.5417 | 49.8264 | 62.6736 | 1.06511 |
| joint_no_descriptor__learned | 53.4722 | 64.4097 | 45.1389 | 62.6736 | 1.05977 |
| raw__learned | 55.5556 | 64.9306 | 47.5694 | 62.5000 | 1.08580 |
| clean_supervised__learned | 53.1250 | 63.7153 | 47.2222 | 62.5000 | 1.06346 |
| joint_bpd__learned | 52.7778 | 64.4097 | 46.8750 | 62.1528 | 1.06238 |
| joint_shuffled__learned | 53.6458 | 63.5417 | 48.9583 | 62.1528 | 1.07389 |
| sae__learned | 54.6875 | 63.7153 | 47.9167 | 60.5903 | 1.11483 |
| bpd_native__learned | 49.6528 | 62.8472 | 43.5764 | 59.8958 | 1.10884 |
| clean_supervised__head_fixed | 46.5278 | 53.6458 | 42.3611 | 53.4722 | 2.45238 |
| joint_random_source__head_fixed | 47.5694 | 53.6458 | 41.4931 | 52.7778 | 2.44715 |
| joint_bpd__head_fixed | 44.9653 | 53.8194 | 41.4931 | 52.0833 | 2.47407 |
| sae__head_fixed | 44.6181 | 52.6042 | 39.4097 | 52.0833 | 2.44929 |
| raw__head_fixed | 44.6181 | 52.6042 | 40.2778 | 51.3889 | 2.40910 |
| pca__own | 27.9514 | 28.2986 | 24.6528 | 26.5625 | 3.53287 |
| joint_bpd__own | 16.1458 | 20.1389 | 15.7986 | 18.9236 | 3.68982 |
| joint_random_source__own | 13.1944 | 10.7639 | 10.5903 | 10.9375 | 3.84675 |

Primary joint-BPD learned minus equal-supervision random-source learned at +8 on withheld graph: **-2.951389 pp**, six positive, fourteen negative, four tied root contrasts. At +32 the contrast is -.520833 pp. The learned joint BPD has lower withheld +8 NLL (1.87627 vs 1.98775), despite lower exact accuracy. With dense output, joint BPD is +1.21528 pp relative to dense random-source at +8 and +.69444 pp at +32, but trails or ties plain controls depending on the population and budget. PCA dense descriptively leads the withheld +32 accuracy table at 77.6042%; raw dense leads seen +32 at 77.0833%. No credible general BPD-specific benefit.

The common fixed head-gradient output span raises the joint BPD accuracy from 15.7986%/18.9236% (own fixed span) to 41.4931%/52.0833%. Learning that output chart raises it further to 46.8750%/62.1528%, while dense joint reaches 51.7361%/76.9097%. This comparison supports learning vocabulary-facing output geometry independently of the transported observation map. It does not isolate pure rank effects from optimizer dynamics and width. The learned rank-four outputs remain below dense controls at the larger label budget.

## Output geometry diagnostics (exposed evaluation)

The common supervised output span retains 71.725%, 69.444%, 67.035% of first-order withheld target-gradient energy across the three visits. The joint BPD own fixed span retains 32.971%, 21.423%, 21.766%. At +32 the learned joint output chart retains 47.462%, 44.505%, 44.657% and has subspace drift .35767/.36814/.43756 relative to the common origin (one minus mean squared principal cosine). A learned chart can improve accuracy while retaining less local gradient energy than its initialization. Gradient retention is a post-freeze first-order diagnostic, not an exact reachability test or runtime feature. All trained constrained charts remain orthonormal and actual off-span leakage stays below 5e-7.

## Native effect prediction

Relative root-weighted squared error on the separate 12-root source-effect bank, zero reference = 1. Each cell lists the three visits. The actual native head is the frozen constructed teacher, not pretrained Inkling.

| Arm | +8 | +32 |
|---|---|---|
| raw__head_fixed | 0.8706 / 0.8883 / 0.9253 | 0.8819 / 0.8766 / 0.9204 |
| raw__learned | 0.8872 / 0.9166 / 0.9379 | 0.8672 / 0.8897 / 0.9293 |
| joint_bpd__head_fixed | 0.8870 / 0.9101 / 0.9305 | 0.8967 / 0.9086 / 0.9279 |
| joint_bpd__learned | 0.9021 / 0.9158 / 0.9372 | 0.8970 / 0.9089 / 0.9411 |
| joint_random_source__head_fixed | 0.8989 / 0.9034 / 0.9314 | 0.9083 / 0.9093 / 0.9327 |
| joint_random_source__learned | 0.9123 / 0.9245 / 0.9356 | 0.9060 / 0.9143 / 0.9494 |
| clean_supervised__head_fixed | 0.8957 / 0.9036 / 0.9322 | 0.8898 / 0.9046 / 0.9292 |
| clean_supervised__learned | 0.9132 / 0.9294 / 0.9466 | 0.8999 / 0.9110 / 0.9417 |
| sae__head_fixed | 0.9003 / 0.9148 / 0.9424 | 0.9045 / 0.8958 / 0.9324 |
| sae__learned | 0.9110 / 0.9329 / 0.9456 | 0.9155 / 0.9208 / 0.9473 |
| joint_bpd__own | 0.8794 / 0.8596 / 0.9009 | 0.8659 / 0.8610 / 0.9019 |
| joint_bpd__dense | 0.9397 / 0.9604 / 0.9733 | 0.9389 / 0.9538 / 0.9732 |
| joint_random_source__own | 0.8947 / 0.8171 / 0.8737 | 0.9340 / 0.8661 / 0.9057 |
| joint_random_source__dense | 0.9438 / 0.9511 / 0.9689 | 0.9492 / 0.9501 / 0.9732 |
| pca__own | 0.8559 / 0.8905 / 0.9217 | 0.8498 / 0.8762 / 0.9172 |
| pca__dense | 0.9373 / 0.9466 / 0.9637 | 0.9372 / 0.9480 / 0.9674 |
| raw__dense | 0.9222 / 0.9478 / 0.9674 | 0.9356 / 0.9516 / 0.9699 |
| bpd_native__learned | 0.9078 / 0.9249 / 0.9415 | 0.8972 / 0.9002 / 0.9337 |
| joint_no_descriptor__learned | 0.9013 / 0.9136 / 0.9331 | 0.8938 / 0.8952 / 0.9324 |
| joint_shuffled__learned | 0.9149 / 0.9282 / 0.9427 | 0.9000 / 0.9060 / 0.9360 |
| random_0__learned | 0.9114 / 0.9137 / 0.9350 | 0.9118 / 0.9146 / 0.9466 |
| random_1__learned | 0.9090 / 0.9296 / 0.9505 | 0.9148 / 0.9166 / 0.9465 |

The joint learned output at +32 has .8970/.9089/.9411 versus random-source learned .9060/.9143/.9494. These small auxiliary prediction differences do not demonstrate task recovery or selective reasoning. The exact intermediate-token result is the primary outcome.

## Replay and decision

Independent offline functional replay of the downloaded CI artifact verified SHA256 11ca71f0cd212aff8c7ca44895f6a4b07aff014a18a3d516baa42a1eabb27b74, 541 members, 534 unique referenced member hashes, and 19,039 checks with zero mismatches. Recomputed exact structured oracle labels and observable hashes, 144 source panels, 1,520 teacher batch-forward/suffix calls, all 50,688 saved token readouts and 50,688 auxiliary effect readouts, capacity, chart drift, gradient retention, root scores, freeze identities and exposure guards. Max logit replay error 7.153e-6 and max effect prediction error 2.278e-7. All saved top-one predictions reproduced. Independent replay did not rerun optimization.

Pinned EvalMath preflight: REDESIGN_OR_PILOT_ONLY. The primary effect is negative and below the registered positive .05 floor; 24 contexts do not resolve the 95/95 matched-sham envelope, no sealed confirmation population. The planning family counts 84 arm-vs-reference choices across strata. All four-stratum results are development evidence; no scientific winner, no historical protected cohort opened.

## Next native experiment

Stop enlarging this structured-model sweep. Use the eight-arm native pilot in lens_tournament_native.py: raw dense, raw learned, joint BPD learned, joint random-source learned, clean-supervised learned, SAE learned, joint BPD common-fixed, joint random-source common-fixed. Keep the actual accepted coda/logit blend as a separate required comparator on the same native capture bank; this fixture does not implement the contest coda. The local entry points bind source-attested checkpoint/factor/adapter identity, full-head reference parity, exact tokenizer token IDs, fixed read positions, source hashes, and separate training/evaluation roots. Use bounded batches and explicit parameter and incremental root budgets. The actual already-loaded Inkling model, real factor weights, same-visit activation banks and competition rules still need owner-side qualification. Native fit/evaluate wrappers have not been run against pretrained Inkling. No contest submission or contest accuracy claim.
