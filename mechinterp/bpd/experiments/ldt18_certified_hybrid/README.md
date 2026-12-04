# LDT-COMP-18: certified hybrid inference

CPU synthetic development study reusing two frozen LDT17 no-feedback checkpoints. No new training, native BPD mechanism, or sealed confirmation.

## Contract
A transition cell holds a nonempty bitmask of admissible successors. Verified cells are singleton. Union over the current state set propagates all possible paths. Unanimous output is sound provided the true initial state, output map and transition behavior obey the registry. Strict routing rejects any previously nonsingleton state. Enumerating every static deterministic completion preserves repeated-cell consistency, under a stationarity assumption and completion budget. The lookup uses O(alphabet_size * 2^states) slots; Registry caps states at 12. Output certainty need not require state certainty.

Exhaustive census: 81 two-state/two-symbol partial tables, four binary output maps, 127 words of length 0–6 = 41,148 cases. Independent brute force agrees exactly. Certified counts: strict 14,412; support 29,716; stationary 31,608. Witness: masks [[1,2],[1,3]], output [0,1], word [1,1,1]; all stationary completions return 1, per-occurrence uncertainty permits both outputs.

## Frozen fallback
Eight panels x 64 roots x 32 words x two repeated checkpoints; four separate development panels of same size. Word lengths 33–48. Withheld cells are simulated by masking known entries. Both extracted machines exactly equivalent to synthetic teacher. Masked operation is an unknown actual symbol, not an acquired new primitive; fallback maps it to gate identity because no corresponding embedding exists. Lossy proxy. Root/seed counts not independent model replicates.

| Panel | Certified coverage % | Neural accuracy % | Hybrid accuracy % | Guess accuracy % |
|---|---:|---:|---:|---:|
| Full | 100 | 72.241 | 100 | 100 |
| Partial4 | 44.141 | 73.511 | 81.885 | 88.721 |
| Partial12 | 5.811 | 71.655 | 72.339 | 75.244 |
| Blocked12 | 0.342 | 68.774 | 68.848 | 74.268 |
| Masked | 77.441 | 72.534 | 91.870 | 93.848 |
| Masked then reset | 100 | 77.539 | 100 | 100 |

Valid contracts: 13,424 support-certified outputs, zero wrong; 3,223 neural errors corrected, zero corruptions. Partial4 stationary enumeration 256 completions, 48.486% certified, 82.764% hybrid accuracy. Identity-biased guesses beat conservative hybrid on several panels, without certificates. Silent drift changes semantics of known set/reset operations; stale registry gives 1,968 wrong of 4,096. Versioned drift quarantines all examples when externally declared version differs. Digest identifies registry contents, not external semantics. Stale/strict/guess controls ignore version deliberately.

Development selects least restrictive confidence threshold with empirical unresolved-output error <=15% and >=100 accepted. Both seeds .9. Evaluation accepted fallback error: partial4 153/803 (19.05%), partial12 224/1584 (14.14%), blocked12 49/1166 (4.20%), masked 76/235 (32.34%), pooled 502/3788 (13.25%). Per-family target fails. No statistical calibration guarantee.

## Timing
Actual CPU symbolic router and neural forwards only on unresolved words; output matches cached evaluation. Four sampled roots per panel/seed, three repeats, median then mean. Excludes loading, generation and registry construction; uses lower-level Router rather than versioned wrapper. Direct neural / hybrid ratios, serial then batch32: full 3.251/26.955, partial4 1.057/1.534, partial12 .715/.940, masked reset 3.266/27.164. Toy workload; no production speedup.

## Active verification
64 new roots, 12 missing cells, 64 planning words and 128 separate test words per root. Eight exact cell oracle queries per arm. Random, uniform-reply mean-coverage ranking and worst-case-coverage ranking. At four queries coverage 15.674/31.384/29.761%; at eight 50.708/59.814/56.897%. Zero certificate errors and monotone coverage. Test labels withheld from selection. Query counts charged; ranking and verifier compute not charged. Uniform reply weighting heuristic; privileged exact synthetic replies.

## Interface and resolution
Registry groups by length, calls fallback only on unresolved registered words, labels answers certified/neural/abstained/version_mismatch/unregistered_symbol. Seven tests pass (initial invalid attribute reference corrected). Trusted version input, prototype not a security boundary or general proof verifier.

Upstream EvalMath preflight blob 0ff062f76f5534d9f18425f986ae3e750397f50c matched locally, strict exit 2. REDESIGN_OR_PILOT_ONLY: development partial12 mean effect vs strongest direct-neural or same-coverage guess-routing controls -.004150390625, sham floor .125, scientific min .05, 64 roots, target .10, hypothetical confirmation 128. Shams reassign routing masks, not physical interventions. Shared model checkpoints, independence not certified, no seal. All prior confirmation cohorts unchanged.

## Replay
Use the LDT18 reproducibility bundle (includes frozen LDT17 dependencies, full receipts, source and checkpoints). In the source directory:
```sh
python -m unittest -v test_contract.py
python router.py
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python experiment.py --prior /path/to/prior/ldt17 --out /tmp/ldt18
python acquire.py --prior /path/to/prior/ldt17 --out /tmp/ldt18/acquisition_receipt.json
python /path/to/prior/ldt17/preflight_current.py --pilot /tmp/ldt18/preflight_input.json --out /tmp/ldt18/preflight_result.json --strict
```
Python 3.10+, NumPy, PyTorch CPU, scikit-learn. Exit 2 expected for preflight. Source blobs checked byte-for-byte. Timing hardware-dependent. Full per-root and per-seed receipts separate from repository summary.
