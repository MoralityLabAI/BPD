# RAM-BPD-03 results

Evidence: TRAINED_SYNTHETIC_DEVELOPMENT_ONLY. Registered protocol dc3a3e7ce1ea90d488b0d97046c789d2c0ed10cf; parent RAM-BPD-02 00d191f143be4410995d4a223a19af28d9f6aaeb. One fitted 1460-weight model per 64 independently generated pseudorandom world. 4096 nested query cases, 15 continuation words per case, 61440 binary targets per arm, 552960 scalar head scores across nine arms. No protected data, native model, GPU, confirmation cohort or paid compute. Model receives the visible bridge coordinate and a corrupted episode cue. Each of four bridge identities has four hidden states, two permutation transitions, balanced binary readout. Generator rejected 36 indistinguishable transition/observation tuples before generating the 256 accepted bridge machines, conditioning this synthetic population on distinguishability. Encoder/transition/head trained with individual state targets, one-step transition targets and scalar observation targets; no multi-word targets. Clean mean squared losses (encoder/action/head): 1/1/1 to 0.0568517741770247 / 0.01013650835038359 / 0.02250704033182323.

## Retrieval and transport

| Diagnostic | Exact whole signature |
|---|---:|
| Symbolic ceiling, true hidden state | 4096/4096 |
| Noise-matched symbolic machine | 4065/4096 |
| Decoded native state + symbolic machine | 4067/4096 |
| Clean cue, learned recurrence | 4088/4096 |
| Noisy cue, learned recurrence | 2914/4096 |
| Canonical bridge identity only | 1024/4096 |
| Full learned donor (unmatched endpoint) | 2918/4096 |
| Full decoded prototype (unmatched endpoint) | 4067/4096 |
| Equal-dose learned donor | 2237/4096 |
| Equal-dose decoded sufficient-state prototype | 3598/4096 |
| Equal-dose learned sham alternatives 0–3 | 1,0,2,1 /4096 each |

Primary ITT learned-minus-prototype exact donor signature contrast -1361/4096 = -33.2275390625 pp; all 64 world effects negative. Root SD 7.3774828279 pp, descriptive two-sided exact sign p=2^(1-64)=1.0842021724855044e-19. Descriptive percentile root bootstrap 20000 draws, Python random.Random(20261209), sorted indices 500,19499: [-35.0341796875,-31.4697265625] pp. No population refutation, equivalence or native transfer claim.

Physical checks: common chord = minimum distance to six candidate endpoints; mean common L2 0.6744269435997202, mean full donor L2 0.7971185056341036, mean casewise ratio 0.8557023230940095. 4094 nonzero deliveries, two no-op cases retained. Maximum radius and chord errors 6.661338147750939e-16 and 4.440892098500626e-16, minimum coordinate zero; all meet preregistered tolerance. Spherical interpolation is in the nonnegative orthant, not necessarily on the learned state distribution. Full endpoints have different doses and are descriptive. Shams are learned vectors from alternative cue IDs within the same bridge, with replacement, then equal-dose interpolation; sham null is a task-specific calibration rather than a validated native manifold null. Recipient correct->wrong and wrong->correct signature counts: equal donor 2910 and 5; equal prototype 2907 and 4. Donor routing is counterfactual transfer, not repair.

## Exposed-data diagnostic

| Depth (all words up to length) | Native | Full learned donor | Full prototype | Equal learned | Equal prototype |
|---|---:|---:|---:|---:|---:|
| 0 | 3852 | 3848 | 4079 | 3678 | 3975 |
| 1 | 3550 | 3558 | 4067 | 3155 | 3841 |
| 2 | 3194 | 3218 | 4067 | 2654 | 3695 |
| 3 | 2914 | 2918 | 4067 | 2237 | 3598 |

All denominators 4096; individual bits and nested words are not independent roots. Correct native decoded state in 4067 cases; 1153 of these fail the native whole signature, 2914 pass. All 29 incorrectly decoded native cases fail. Correct donor decoded state in 4067, of which 1149 fail full-donor signature. Native per-bit accuracy 58756/61440 (95.6315%) vs complete signature 71.1426%. This identifies a downstream fidelity gap conditional on decoded state in this toy. Training transitions only on ideal prototypes and testing encoder-produced off-prototype vectors is a distribution mismatch; these data do not establish which individual transition, head or geometry causes the errors. Diagnostic depth and conditional tables are retrospective, one preregistered primary comparison only.

## EvalMath
Pinned upstream preflight: https://github.com/MoralityLabAI/EvalMath/blob/814bc8f4bdac895f13c2811a204ba711503b8516/skills/evalmath-mechinterp-power/scripts/preflight.py ; git blob bc45006d675378ab963aae42dd3270939e25e150, SHA256 9b6ce098facb1265b067866a8b9d42902f2f6f85993e23963db9d362016af602. Reconstructed exact script bytes from connector payload and verified git blob and SHA256 before Python 3.13.5 invocation. Pilot input verified blob 2440d5d7cf9cf5581f10ff8d088114608b34319b and SHA256 83f4ff5090e5266c39838d5d49d56367a181f34b100134598a5c71d5338f6201. Ran python preflight.py --pilot pilot.json --strict --report --out preflight.json, strict exit 2. Output SHA256 a537d1ee1f652f94c149aca26ec13376405e86b3fe3b1751703928fbca0caa0f. NO_POSITIVE_PILOT_SIGNAL, statistical gate BLOCKED, reasons heldout_unsealed and pilot_effect_not_above_mechanistic_variation_floor. 95/95 sham upper tolerance bound 1/64 (rank 64); minimum effect 8pp, target 20pp, resolution 1/64, effective floor 8pp; approximate resolution 10.5836pp at hypothetical 64 future roots, nominal power 5 roots only for hypothetical positive target and not evidence supporting that target. Stop scaling this contrast; no confirmation authorized. Independent unit world and fitted model; distinct generator seeds only, no external root independence audit. Four repeated corruptions/episode and 15 continuation words are nested observations.

## Reproducibility and limits
From this directory, node pilot.js > replay.json (stdlib only, two deterministic runs and assertions in one invocation); compare spec with pilot.json, receipt excluding cases with roots.json, concatenated cases_0..3.json with receipt.cases, and scoreShards with trimmed scores_0..15.b64. Each score shard is lossless little-endian Float64 base64, 34560 scores, order case/arm/breadth-first word. node audit.js independently checks archived masks, depth counts, physical receipts, all root effects and sham differences. Original source ran twice identically in CPU V8 isolate; third run verified pilot parity and completed score shards 13–15 after Code Mode per-call tool limit interrupted uploads. No scientific reroll. Native shared-tree vs independent sequential forward scores match exactly on all 4096 native cases in generator; both use same fitted weights and operations. Remote readback audits covered 4096 cases and 552960 finite scores, zero mask errors, all primary/sham effects verified. 28 artifact hashes in MANIFEST.json. Standalone Node execution and hosted CI/full BPD suite not run. Exact Python preflight executed locally; direct HTTPS git access blocked by DNS, connector writes succeeded. Model weights and vectors reproducible from code, not stored individually; physical receipts are audited for consistency, not independently re-derived from full saved vectors. Protocol line 'seven? arms' is a typo; the listed nine arms were implemented and all reported. This is a toy with supervised state prototypes and known codebooks; no graded recruitment, continual learning, BPD factorization, capacity-matched feedforward learner or empirical manifold validation. State machine is noise-matched on cues but has known transitions, a structural ordinary algorithmic baseline, not compute/parameter-matched. No sealed data accessed.

## RAM-BPD-04: proposed mechanism
Prioritize support mismatch. Freeze new development worlds; compare prototype-only transition training, equal-update noisy-state transition training, fixed nearest-prototype projection after every action, and learned denoising at the same inference cue and state information budget. Match training updates and parameter counts where possible; explicitly report projection overhead and its privileged known codebook. Preserve both raw and equal-dose transport, complete sufficient-state baseline, bit and signature errors by depth, and independent root uncertainty. Test one primary causal contrast against the stronger available analytical projection, not random alternative episodes. Use fresh world seeds, independent calibration and strict EvalMath; do not train or open confirmation. If prototype correction solves the issue, isolate the minimal useful learned correction before attempting novelty-gated recruitment or BPD subspace factorization.
