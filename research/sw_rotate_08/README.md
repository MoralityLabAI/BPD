# SW-ROTATE-08 | full-graph uncertain routing
**REDESIGN_OR_PILOT_ONLY; both registered advancement gates failed.** Follow-up to SW-ROTATE-07 at 9759740685ac971462279a76c84bc6c08702ae5d. Registration 2f18a92e4992911dc0bc3f15ce39fec5286be941. Executed source blob b52d2d0a4ba4aef155b86f6ba04a2668274b7d7b. No confirmation or native transformer inference.

## Design
192 train, 64 development, 64 separate calibration graph families. Six layers, eight symbols, two permutations per layer, independent uncertain switches with known public evidence and reliability. One noisy query, choose final destination. The teacher integrates latent switches and hypothetical reports. 832 numerical distribution checks against full 64-switch-assignment enumeration pass to 1e-12. All passes receive the same graph and evidence; warm state is the report-selected path. Synchronous graph propagation is hardcoded, local posterior calibration learned. Thus added passes expand effective receptive field despite identical available evidence. This is not a generic model's computation-only mechanism. No hidden switch is given to selector. Initial reports are uniformly generated public instances; reward integrates the corresponding posterior, not prior-predictive report frequencies.

Nine CPU fits (three seeds x three architectures), 512 optimizer steps, batch64, same sampled histories per paired seed. Train local posterior MAE 0.0819–0.0977, terminal TV 0.1227–0.1432. All exceed registered limits .04 and .08, respectively. Exact full vs exact warm-state three-pass reference gap 5.3775 pp, below 8 pp. All scheduled depth readouts retained as explicitly allowed development diagnostics. No advancement.

## Results
Expected reward percentages on 64 balanced development families:
| Arm | Pass1 | Pass2 | Pass3 | Pass4 | Pass5 | Pass6 |
|---|---:|---:|---:|---:|---:|---:|
| R | 27.2849 | 28.0519 | 29.6551 | 31.6069 | 32.3715 | 33.3937 |
| U | 27.2849 | 28.0608 | 29.6300 | 31.5753 | 32.3486 | 33.3105 |
| P | 27.0441 | 27.7730 | 29.5070 | 31.2682 | 31.8183 | 32.8786 |

No-query 29.3805%; train-optimized fixed query (layer index 3) plus exact decoder 31.8807%; entropy-greedy plus exact decoder 34.4543%; exact teacher 36.3481%; exact three-pass warm-start reference 30.9706%. R6 query-only with exact decoder 34.4345%; R3 query-only 33.0427%. Mixed decoder baselines are stronger reference policies, not strictly matched learned readouts. R 129 parameters, U 774, P 102; nominal posterior MLP MACs per layer per pass 112,112,14 respectively, excluding graph propagation and activations. P is only approximately parameter matched; no wall-clock match. The freeze control is the pass3 readout of the same full six-pass forward, hence identical to R3 by construction.

All eight contrasts (pp; wins/ties/losses per family): R6-R3 +3.73859 (48/5/11); R6-U6 +0.08328 (21/31/12); R6-P6 +0.51517 (40/7/17); R6-fixed +1.51308 (42/0/22); R6-entropy -1.06056 (21/4/39); R6-R3 query-only +1.39180 (41/7/16); R6-freeze +3.73859 (48/5/11); R6-mean sham +1.28696 (39/11/14). R3 exact optimal policy count 397/1536, R6 628/1536, recovery 347, corruption 116, 1340 branch destination changes. Repeated source/seed outcomes nested within 64 families. Tied vs untied difference too small to warrant a tying benefit. Analytic calibration and propagation provide a simple stronger solution.

## Controls and strict preflight
Mean original pass3 displacement L2 .124310; projected random sham actual .088842 (71.47% of original), distance from original .114139; 47.98% of measured layer displacements zero (includes clamped source/converged states). Permutations preserve norm before clipping/renormalization, but projection breaks post-intervention dose matching. This is an imperfect direction control, not a causal-null certificate. Mean sham rewards 32.03435 and 32.17919%. EvalMath uses opposite directions of the same two-sham difference as specified in registration; these are not independent sham replicates. Development max 3.2424 pp, separate calibration max 6.4870 pp, nominal order statistic rank64 conditional on independent families. Fit sharing and independence unaudited. 8 pp scientific minimum dominates; 15 pp planning target; MDE 10.3609 pp at 64 hypothetical families, estimated 8 units for 80% power at hypothetical target. Observed effect fails floor; strict upstream preflight exit 2, unsealed development. No equivalence or confirmation.

## Replay and evidence
Python 3.13.5, PyTorch 2.10.0+cpu, deterministic algorithms, one CPU thread. Full nine-model training and readouts executed twice; summary, pilot and raw action rows were byte-identical. Fit digests in summary. All compact family rows verified independently: 128 x 9 signed little-endian int32 values, micro-reward units, zlib/base64; first 64 development then 64 calibration; eight contrasts in verify.py order and sham1-sham2. Complete full-precision raw rows are reproducible from source and SHA-256 locked (1ff5ecb6a1b3ef4ea6d5d4a3ba10f3f49f7629b8e590ce3c61ca8f7ba4292fff); the large raw file is in the downloadable local archive rather than checked in, with no separately serialized weights. Remote source, compact receipts and report manifest checked. No cross-host or hosted CI verification at handoff.

```sh
sha256sum -c SHA256SUMS
python verify.py
python preflight.py --pilot pilot.json --strict --out replay-preflight.json
# expected exit 2
cmp PREFLIGHT.json replay-preflight.json
python run.py replay
cmp summary.json replay/summary.json
cmp pilot.json replay/pilot.json
python verify.py replay/rows.json
```

## Next
SW-ROTATE-09 should first isolate the failure in posterior calibration: exact log-odds calibration, direct supervised calibration on the finite public feature table, then compare learned transition residuals with the analytic baseline. Move to correlated hidden switches or unknown channel reliability, where analytic independent-factor propagation is insufficient, only after fidelity and headroom gates pass. Prospectively match post-projection displacement or use a simplex-preserving transport null and independent calibration. Keep compute-only, query-selection and decoder effects separate. Preserve 08 as a negative advancement result.
