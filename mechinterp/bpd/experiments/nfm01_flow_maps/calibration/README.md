# NFM-01F: independent sham calibration and restart reliability

2026-12-07, CPU synthetic development only. Base d54880fa3aa31f981eb51d84d38aa096fe122d89, registration 79764a767fdf9952d194cafb055730d3a9155fde, seed-audit amendment 0d1269edbbd3c5a9ee4f2c6f1e62d4736ec6fa81. Python 3.13.5, PyTorch 2.10.0+cpu, deterministic one-thread workers, three worker processes. E receipt audit passed. No native weights, protected data, GPU or confirmation.

## Geometry-only reliability

Use normalized compression objective on one-step teacher Jacobians and the known 3+4 split, as in E. Fixed three restarts versus adaptive rule: always perform three, then continue until best train objective <=1e-6 or 12 starts. Same first three initializations, no dev selection. Success is oracle max principal angle <=0.1 degrees. Initial G: 31/64 fixed, 56/64 bounded, 192/379 total starts, average search times .229805/.448786 s. Seed audit found 34 of G's rotations overlap C (two also E), so G is partly exposed. Preserve all outcomes. D/E also reused some C rotation seeds; no claim of fresh rotation generalization for those overlapping worlds. C calibration in this study (64 roots, seed base 261036000) is disjoint. G2 is a separate preregistered post-audit rerun using the identical geometry_world function at indices 200..263, seed base 261046000. G2: 27/64 fixed, 56/64 adaptive; 192/371 starts; average search time .253361/.489827 s. Objective pass agrees with angle pass in every G/G2 world. G2 still has eight failures, four near misses .145-.841 degrees and four incorrect blocks around 85 degrees. Neither set is pooled with calibration. The stopping criterion is a numerical diagnostic, not proof of subspace identifiability.

## Frozen E calibration

64 fresh independent rotation/train/dev/fit worlds within one fixed synthetic teacher family; 512 training pairs, 256 development inputs each, 400 updates per fit. Frozen E three-start structure and Cayley flow (1521 params) versus paired quotient MLP (1454), linear inverse and four random isotropic shams. Primary diagnostic: all eight original ambient signs reconstructed using actual teacher endpoint and same copied source scalar stash; equal L2 corrections relative to linear inverse. Extra one-step teacher Jacobian queries used by flow initialization are an information/cost advantage. No method selection from G/G2. No full-head causal or deployment claim.

| Outcome | Correct sign vectors /16384 |
|---|---:|
| Linear baseline |7155|
| Flow |13686|
| Raw MLP |11797|
| Matched MLP |11908|
| Shams 1-4 |5388, 5282, 5328, 5431|

Primary +1778/16384 = +10.85205pp; 58 wins, 5 losses, 1 tie; exact two-sided world sign p=1.6623508125590547e-12. Descriptive 10000-resample root bootstrap 95% [8.831787,12.872314]pp (seed 261036999). Root SD 8.273967pp. Flow recovery/corruption 7143/612; MLP 5813/1060. Mean dose .834694731, max 2.84289145, parity discrepancy <=4.768372e-7. Forward MSE .005936555 vs .042922014; inverse MSE .007334685 vs .021833483. Mean fit wall time 1.037527 vs .276945 s with three parallel workers, not standalone latency. Frozen geometry recovered 32/64 blocks. Post-hoc angle-pass/fail strata both retained; descriptive effects +17.236328pp (32) and +4.467773pp (32), no causal mediation claim. All FP32 roundtrip gates passed, maximum 6.67572e-6; BF16 maximum .16015625, no BF16 fidelity claim.

## Registered gate

One primary comparison, alpha .05, scientific floor 8pp, measurement resolution .390625pp, target 16pp. 64 independently drawn calibration worlds support sample-maximum 95/95 upper tolerance bound (coverage 1-.95^64), 19.53125pp on each world's maximum absolute sham-minus-linear accuracy change. This exceeds both observed effect and target. The bootstrap interval lies below it. Strict pinned EvalMath exit 2, REDESIGN_OR_PILOT_ONLY: heldout unsealed, target below floor, pilot below floor, confirmation underpowered. Estimated resolvable effect at hypothetical 128 roots 21.5801pp; no finite root-count estimate for target 16pp. Nominal sign significance does not resolve this scientific gate. Sham design often degrades a baseline, but the registered absolute sham envelope must be honored. No sealed confirmation and no native causal inference.

## Replay and provenance

Run python audit_f.py from this directory (stdlib; verifies 131072 exact outcome bits, per-world effect and recovery/corruption accounting, geometry flags and start counts, source locks, bootstrap/sign inference and pinned EvalMath). Then optionally OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python pilot_f.py --workers 3; python geometry_replay.py; python ../preflight.py --pilot pilot.json --strict. Original full runs exit 0, geometry correction exit 0, local receipt audit PASS, strict exit 2 is intended. Cross-host training reproducibility and hosted training replay untested. Original timings are host-dependent; preserve original receipts before replaying.

Five masks.00..04.gz.b64 fragments concatenate, base64-decode then gzip-decompress to 16384 bytes SHA256 046b6d55b9eb3337081cfb479e33ddfaf2183d5d900325b46471d898ec9c2379. 64 worlds x eight big-endian 32-byte masks (linear, flow, raw MLP, matched MLP, shams 1-4; bit j is case j). geometry_compact.json preserves exact success masks and per-root starts for both cohorts. Full raw JSON files (all restart scores, per-world input hashes, full floating metrics, masks, timings) are in downloadable replay archive; remote compact receipts plus source reproduce them. Raw SHA256: geometry.json 0c1e0deb96c5e1ed6acfc5a3d987ce6dc650bbd94f6a1e3f7e6aea48be3e7efe; geometry_replay.json 12b4f984d57d75e659fae0864f876ff5a766af2ab90e7e3de190b1215a64e58f; calibration.json fa7e636db6aa51925797ac29e1a7cc33e3ce9630c36e2810987a941d3edbd303. SHA256 of ordered concatenated per-world input-hash strings (keys sorted): G 9c15cebee47cc56aeea96da1bab5a7b5babce48ec00ea647cb1599bed84b4ad0, G2 b477e11e17215ab253fd7669588c4cbe82a9bd97c51443155c9046745d3d3617, calibration 1a92167fe4f2db4c69f1bb449a7ebd4cb9f564c24c1c570055352b3bd4195102. Source locks in audit_f.py.

## Next decision

Do not scale this frozen method to native GPU or confirmation on these data. NFM-01G: pre-register a new development-only test with disjoint seed registry and query-matched MLP/structured baseline that also receives the one-step teacher geometry. Use a stronger directional matched-null control and explicitly distinguish reconstruction quality from a native causal outcome. Independently calibrate the new null on at least 59 worlds; report old absolute sham gate alongside new gate. Adaptive search is now justified as a geometry candidate, but its learned downstream effect has not yet been measured; freeze it before any fresh downstream readout. Investigate JVP sketches and BF16 stability only after a credible accuracy/cost improvement.
