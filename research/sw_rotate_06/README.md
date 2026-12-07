# SW-ROTATE-06: balanced recurrent student pilot

**REDESIGN_OR_PILOT_ONLY.** Development follow-up to [SW-ROTATE-05](https://github.com/MoralityLabAI/BPD/tree/e655edc8fc3429704bf6d5a495dd7faacd64d7fb/research/sw_rotate_05). Registration at b451e77447df70b94a3562711664973d8f1982b7. Executed source blob d6aa3eb0b8b9ac4369c7fc5fcd85f36deecb83f7. All six CPU fits completed; no post-development tuning.

## Design and exact teacher

384 distinct permutation-pair training families, 64 disjoint development families, 64 disjoint calibration families. Four public histories per family; 1,536 training histories, 256 development histories and 256 calibration histories. Randomized public routing tables A and B, report noise, channel quality, partner debt and deadline. Hidden context/target labels averaged exactly under the balanced family prior. Student input only public features. First context-query policy is fixed and shared; the student learns the second query. Mask enforces deadline eligibility. 487 finite teacher/fixed-baseline checks passed; no selected action violated eligibility.

Context-first oracle mean 78.010559%; global two-query reference 78.016663%; optimized fixed two-bit schedule 69.189453%. Context-first is globally optimal on 62/64 development families. The fixed comparator can use both episodes for bit queries; this is the strongest fixed schedule, not a context-first matched policy. Teacher labels break exact action ties deterministically, so label agreement is stricter than value agreement.

## Registered neural comparison

Each fit: 512 AdamW updates, batch 128 sampled from the same training histories, width 32, deep supervision at four depths. Three seeds (6101, 6102, 6103) per model. Recurrent transition tied across passes; feedforward transitions untied. Same per-depth forward multiply-accumulate count (2,240 / 3,520 / 4,800 / 6,080); recurrent 3,336 parameters vs feedforward 5,448. Not parameter matched or empirically wall-clock matched. Policy readout uses an exact downstream decoder; student is not an end-to-end language model or a native looped transformer.

| Policy | Mean exact held-out reward | Teacher-label agreement |
|---|---:|---:|
| Random eligible | 57.8058% | n/a |
| Shuffled teacher routing | 51.9180% | n/a |
| Entropy greedy | 59.9854% | n/a |
| Optimized fixed | 69.1895% | n/a |
| Context-first exact teacher | 78.0106% | 100% |
| Full adaptive reference | 78.0167% | n/a |
| R1 | 58.7794% | 23.4375% |
| R2 | 58.9737% | 23.9583% |
| R3 | 58.9213% | 24.0885% |
| R4 | 58.8181% | 23.6979% |
| FF1 | 58.7606% | 22.7865% |
| FF2 | 58.7402% | 22.6563% |
| FF3 | 58.6288% | 22.9167% |
| FF4 | 58.2530% | 21.6146% |

Primary R4−FF4 +0.5651 pp (37 wins / 8 ties / 19 losses). Registered secondary contrasts, pp (wins/ties/losses): R4−R1 +0.0387 (29/6/29); R4−R2 −0.1556 (27/14/23); R4−R3 −0.1033 (17/32/15); FF4−FF1 −0.5076 (26/9/29); R4−fixed −10.3714 (1/0/63); R4−shuffled +6.9000 (63/1/0); R4−entropy −1.1673 (18/0/46). All eight registered contrasts reported. Scores are expected rewards over balanced hidden worlds, not sampled binary accuracies. Three paired fits averaged within each family; 64 family-level units, not 192 independent fits or 768 independent histories. R4 training label accuracy 27.99–30.01%; FF4 26.04–27.80%. Weak training fit limits interpretation of the depth result. The recurrent cell does not establish a learned compositional routing algorithm.

## Preflight and evidence boundaries

Strict upstream EvalMath preflight (exact source blob 0ff062f76f5534d9f18425f986ae3e750397f50c) exit 2. Primary effect 0.5651 pp, sigma 2.8288 pp. Development seed-swap sham maximum 20.3125 pp; separate 64-family calibration maximum 15.625 pp. Nominal 95/95 order statistic at rank 64; independence unaudited because model fits are shared, families draw from the same finite permutation space, and shams measure fit variability rather than a calibrated causal null for every intervention. Scientific floor 8 pp, actual variation floor 20.3125 pp, target 15 pp below floor. MDE 21.5770 pp at hypothetical 64 confirmation units; undefined required sample size for registered target. Readout unsealed; no confirmation split generated. No equivalence, native-model or mechanistic causal claim. Exact teacher structure remains a constructive result independent of the weak learned policies.

## Reproduction

Python 3.13.5, torch 2.10.0+cpu, one CPU thread, deterministic algorithms. Executed full training twice; summary, policy rows, pilot and teacher history exports matched byte-for-byte, including six weight digests. Model parameters are reproducible from seeds; checkpoint tensors were not serialized. The remote bundle uses compact lossless action receipts rather than large derived JSONL files: actions.zlib.b64 contains 128 families × 6 fitted policies × 4 depths × 4 reports = 12,288 actions, packed as 3-bit indices then zlib/base64. verify.py regenerates and SHA-256-checks all 128 rows and 2,048 teacher histories from exact source and packed actions without fitting, verifies eligibility, all primary and sham effects, and the calibration maximum. It passed locally. Packed receipts and preflight, summary and source blobs independently matched local bytes on GitHub. No hosted CI or cross-host replay yet.

Run in the bundle directory:

```sh
sha256sum -c SHA256SUMS
python verify.py
python preflight.py --pilot pilot.json --strict --out replay-preflight.json
# expected exit 2
cmp PREFLIGHT.json replay-preflight.json
python run.py replay
cmp summary.json replay/summary.json
cmp pilot.json replay/pilot.json
cmp decoded/rows.json replay/rows.json
for x in train dev calibration; do cmp decoded/${x}_teacher.jsonl replay/${x}_teacher.jsonl; done
```

## Next decision: SW-ROTATE-07

Keep this negative result unchanged. Before another depth-effect experiment, establish a strong learned fit on independent families. Replace flat concatenation with tokenized routing edges and query candidates, use a shared message-passing transition, and supervise intermediate one-hop states as well as terminal value targets. Include an equally structured untied architecture, a strong analytic lookup comparator, shuffled edges and target-aligned nulls; match parameter and/or inference budgets in separate arms. Prospectively vary route length, train/test composition and label symmetries. Require predeclared training and development fidelity gates plus recoverable reward headroom before testing extra passes. No expansion to confirmation or native transformer intervention until the relevant gates pass.
