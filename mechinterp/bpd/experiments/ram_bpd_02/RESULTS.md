# RAM-BPD-02 results

Evidence: TRAINED_SYNTHETIC_DEVELOPMENT_ONLY. Protocol registered at 4d0585007fe98f82516bb957eb9f1f539f018a4d before scoring. Parent RAM-BPD-01 dd369e9d3848b29a2d35e5e2f7f33c7eaa1a0d86. 64 distinct synthetic worlds, one separately fitted model per world, 24 nested queries/world, 1536 queries total. 3072 trainable scalar weights/model; 1152 online edge updates/model (12 epochs x 3 contexts x 16 edges x 2 cues). No composed labels in training. No GPU, historical protected cohorts, native weights, or confirmation.

| Arm | Clean | Noisy | Earlier contexts noisy | Latest context noisy |
|---|---:|---:|---:|---:|
| Tied ReLU | 1536/1536 | 1439/1536 | 966/1024 | 473/512 |
| Tied linear inference, same fitted W | 1536/1536 | 1440/1536 | 965/1024 | 475/512 |
| Noise-matched graph | 1536/1536 | 1514/1536 | 1012/1024 | 502/512 |
| Exact symbolic ceiling | 1536/1536 | 1536/1536 | 1024/1024 | 512/512 |

Mean clean edge squared loss 1.0 -> 0.08426150195. Noisy context 1529/1536, recipient first-hop bridge 1478/1536, donor first-hop bridge 1459/1536. All roots retained.

## Primary causal contrast

Recipient r and donor d are real unit vectors. Replace r with d, or with an equal-radius equal-chord vector directed toward the nearest decoded donor bridge prototype; the four random-direction controls use the same chord and radius. All 1536 donor doses nonzero, mean L2 1.1051769560; maximum radius and dose mismatch both 6.661338147750939e-16 (tolerance 1e-8). Same inferred context and destination head across intervention arms.

| Intervention | Donor target hits |
|---|---:|
| Full learned donor | 1429/1536 |
| Decoded prototype | 1460/1536 |
| Random shams 1–4 | 132,153,142,133 /1536 |
| Unmodified recipient | 16/1536 |
| Noise-matched graph donor lookup | 1517/1536 |

Primary full-minus-prototype ITT = -31/1536 = -2.018229pp. Root SD 5.249096pp; positive/negative/tie roots 11/29/24. Descriptive two-sided exact sign test on non-ties p=0.006426576095691416; percentile root bootstrap 20k draws, Python random.Random(20261209), sorted indices 500 and 19499, interval [-3.3203125,-0.78125]pp. These are development-only estimates; no equivalence or population refutation. Donor swap changes wrong recipient to correct in 3 cases and corrupts 1433 initially correct cases; prototype 2 recoveries, 1439 corruptions. Donor transfer measures counterfactual identity routing, not repair.

## Resolution gate

Official pinned [EvalMath preflight](https://github.com/MoralityLabAI/EvalMath/blob/814bc8f4bdac895f13c2811a204ba711503b8516/skills/evalmath-mechinterp-power/scripts/preflight.py), git blob bc45006d675378ab963aae42dd3270939e25e150, SHA256 9b6ce098facb1265b067866a8b9d42902f2f6f85993e23963db9d362016af602. Python 3.13.5 executed exact upstream bytes after git blob verification and exact pilot input blob verification. Strict exit 2, NO_POSITIVE_PILOT_SIGNAL, statistical gate BLOCKED. Sham 95/95 upper tolerance bound 25pp (rank 64); scientific minimum 8pp, resolution 1/24, planning target 20pp, one registered contrast. Effective variation floor 25pp; approximate resolution at planned 64 roots 26.8382pp, no power estimate for target below floor. Reasons: heldout_unsealed, target_below_mechanistic_variation_floor, pilot_effect_not_above_mechanistic_variation_floor, confirmation_underpowered. No confirmation authorization. No new heldout root bank instantiated.

## Scope and design limitations

This is a supervised associative toy, not a trained BPD factorization or reproduction of the RAM conditioning model. Context prototypes and bridge prototype dictionary are available to all relevant controls; context matrices are fitted separately. Graph is noise-matched on context/key cues and uses exact stored edges; it has lower capacity/compute and is not parameter matched. The linear arm reuses fitted weights with a different inference nonlinearity; it is not independently trained or a separately parameter-matched feedforward baseline. Training and evaluation noise draws use separate RNG streams, but identical transformed cues can recur; these are within-world development readouts, not unseen-world generalization. Earlier/latest refers to context index, not forgetting: no sequential overwrite, novelty-based recruitment, or continual learning is evaluated. Sphere controls equalize L2 radius/displacement but may leave the nonnegative ReLU activation manifold; sham pairwise variation is not a validated native null. Donor/prototype controls have available codebook and displacement information. Parity asserts repeated head readout and archived-score argmax, not independent native head implementation. All output scores (cosine-like destination scores, not calibrated logits) for seven native/intervention arms preserved in four shards; training loss and all predictions and per-case measured norms archived. Full vectors and checkpoints can be reconstructed deterministically by rerunning the generator but are not individually stored. No independent root provenance audit beyond fresh generator seeds.

## Replay

From this directory run `node pilot.js > replay.json`. Source has no dependencies; executes twice and checks exact output, radius, dose, head argmax and coverage. Initial execution ran twice in CPU V8 isolate with identical output. Standalone Node replay and hosted CI/full BPD suite not yet run. Compare `spec` and `receipt` in replay.json with pilot.json and receipt.json; compare `logits` with concatenated logits_0.json through logits_3.json. Use pinned upstream script and `python preflight.py --pilot pilot.json --strict --report --out replay-preflight.json`; expected exit 2. The actual Python invocation was performed in local container; direct HTTP fetch failed DNS and connector bytes were transported and SHA-verified. MANIFEST.json locks nine artifacts. Remote readback audit parsed 1536 unique query records, 64 root summaries, 10752 score vectors, 86016 finite scalar scores, zero argmax mismatches, all registered paired root effects and sham differences, and matched displacement/radius. SHA256 of pilot and preflight matches executed local bytes. No protected data, paid compute, or merge.

## RAM-BPD-03 proposed

Stop scaling this contrast. Create a new CPU development protocol where the same visible bridge identity has several continuation-relevant episode states (e.g. same box with distinct lock state and context transition), so prototype-only routing becomes insufficient by design, while the complete context-aware state-machine baseline remains a structural control. Predefine partial observability and distinguish retrieval failure from compression/transport failure. Use independent new generator worlds, frozen capacity and cue budgets; compare learned recurrent state, full decoded sufficient-state prototype, context-aware graph/belief-state, and equal-dose manifold-aware shams. Calibrate sham precision with more within-world queries and independently sampled worlds; run EvalMath before any larger scale or sealed readout. If justified, introduce sequential episodic recruitment versus fixed-capacity overwrite at matched memory and compute in a separate preregistered stage. No native BPD or TinyLoRA scaling yet.
