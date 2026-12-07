# NFM-01E: train-only local Jacobian structure (2026-12-07)

CPU synthetic development, one fixed eight-dimensional additive-shear teacher family with one erased coordinate, independently rotated in each of 12 fresh worlds. Base 65afad89c42a7b815fe61670200fb6ba60bb9738, protocol 392c467042123d7debb907be4e7a1b2cba04990f. Python 3.13.5, torch 2.10.0+cpu, deterministic algorithms, one thread. Source frozen locally before scoring; SHA256 2779fffbafc0876f4d5f385b06cd65ab5513329e25653bc88adfd2e2426c57e4. No protected cohorts, native model, GPU or confirmation.

## Construction and access assumptions

Recover rank-seven quotient from 64 training-anchor eight-step finite-difference Jacobians. Additional one-step central differences (h=1e-4, FP64) at the same training anchors estimate local J in quotient coordinates. In the original 3+4 shear split the four-dimensional b subspace satisfies P_b (J-I) P_b=0: the b-update adds a function of a only. Minimize mean squared compression U^T(J-I)U relative to mean squared J-I over orthonormal 7x4 U. Three Gaussian initializations, 200 Adam updates each, training-only minimum objective selects candidate. QR completion supplies the remaining three coordinates. Learn a Cayley correction jointly with the affine flow (21 extra parameters), or freeze the recovered basis. The method knows the 3+4 split and has one-step teacher query access; it is a structure-biased initialization, not a general theorem about latent recovery. Original shear basis is used only for privileged comparison and projector-overlap diagnostics.

All 12 recovered rank 7. Eight recovered the four-dimensional block to max principal angle below .019 degrees (objective < 6e-8). Four failed, with overlap about .751 and max angle >85 degrees; all are included. Their selected objectives .0499-.0997 are much higher, but no rejection or adaptive retry was allowed. Mean rank discovery .00247 s, additional structure search .22566 s. Discovery queries (64 x 16 central-difference one-step endpoints in addition to eight-step geometry queries) are extra information not used by ordinary MLP fit; this must be counted as an access/cost advantage when comparing algorithms.

## Raw reconstruction and cost

512 eight-step train pairs and 256 dev inputs per world; same 400 updates, batch 128, learning rate .003. Common flow initial weights and minibatch order per world. All arms have identical actual eight-step endpoint and copied source scalar stash. Flow 1500 parameters, learned rotation flow 1521, MLP 1454. Source-only fitting, no dev choice.

| Arm | Correct signs /3072 | Mean forward projected MSE | Mean ambient inverse MSE | Mean fit seconds | Cached B1 forward/inverse us |
|---|---:|---:|---:|---:|---:|
| SVD flow |1705|.13998933|.06641177|.887683|140.623/147.308|
| Random flow |1516|.10349632|.08744998|.889655|137.497/144.148|
| Identity Cayley flow |1901|.05821649|.04616893|1.039218|137.062/141.673|
| Fixed Jacobian flow |2566|.00724154|.00924642|.890340|140.529/143.062|
| Jacobian Cayley flow |2620|.00618060|.00653706|1.059160|137.037/144.430|
| Privileged aligned flow |2687|.00349493|.00314068|.877404|134.026/142.016|
| Quotient MLP |2218|.04674668|.02253153|.274627|15.103/15.216|

Linear inverse 1330/3072. Jacobian Cayley improves over identity initialization in all 12 worlds and over raw MLP in 11/12. It beats privileged fitted alignment in 7/12 worlds (privileged alignment is an information control, not a strict fitted-score upper bound). Aggregate improvement over identity 719/3072, recovering 719/786 of identity-to-privileged aggregate sign gap. Additional geometric search + fit about 1.287 s vs rank discovery + MLP fit .277 s; cached inverse ~9.49x slower than MLP. These are local B1 synthetic timings, not serving claims; finite-difference teacher and optimization cost measured only on this tiny example.

## Registered primary

Independent unit is one fresh synthetic world with independent rotation, draws and fit seeds, all within the same teacher family. 12 units, 256 repeated cases per unit. Equal ambient L2 displacement from linear inverse; primary learned Jacobian Cayley vs quotient MLP correction direction. Same source scalar, matched dose and four isotropic quotient shams per case. Baseline 1330, flow 2620, matched MLP 2202, shams 1028/993/997/1041. Flow recovery/corruption 1396/106, matched MLP 1066/194. Mean dose .84375858, max 2.94494987, max parity discrepancy 2.38419e-7. Primary mean +418/3072 = +13.606770833 pp (11 wins, one tie), world sigma 7.450478 pp. Scientific minimum 8 pp, resolution .390625 pp, target 16 pp, one primary comparison, alpha .05. Observed worst sham 17.1875 pp. Required 95/95 sham bound cannot be estimated from 12 worlds; hypothetical 128-world planning estimate of 9.84494 pp resolution and 7 required worlds uses an uncalibrated floor. Pinned EvalMath REDESIGN_OR_PILOT_ONLY (heldout unsealed, sham quantile uncalibrated). No mechanistic admission despite positive pilot. Reconstruction uses oracle endpoint; not native task-causal repair. No equivalence, serving, calibrated density or distribution matching claim.

## Precision and limitations

All FP32 and dose gates passed. Jacobian Cayley max orthogonality error 4.76837e-7, self-roundtrip FP32 7.27177e-6, FP64 9.68821e-7 (FP32 initial basis limits precision), BF16 .125. BF16 uses FP32 rotation solve and cast; no BF16 fidelity gate met or claimed. No full-head parity, speedup on a real transformer, teacher-query budget at transformer width, independent teacher family, or sealed confirmation. Optimization failures explicitly retained.

## Replay

From this directory: python audit_e.py (standard library), then python pilot_e.py (CPU). Local full training exited 0; audit passed 39,936 exact outcome bits and source/dependency locks, totals, recovery/corruption and EvalMath. Source was smoke-tested on a separate seed before the registered worlds. Hosted training replay not run. Cross-host numeric portability untested.

masks.b64 decodes to 4992 bytes, SHA256 94cbcee549a03d6f27a94bd39500d43751a925fbf26bf99dc35fe2b0016ea8dd. 12 records each of 13 big-endian 32-byte masks, order linear/SVD/random/identity Cayley/fixed Jacobian/Jacobian Cayley/aligned/raw MLP/matched MLP/sham1..4. Bit j = case j. world_geometry.csv, world_inputs.csv and world_metrics.csv preserve the compact per-world geometry, all restart scores, input hashes, cost and precision measures (floating CSVs rounded). Full raw receipt.json SHA256 df3005134f81df4ef351e66d531a54ed73dbbfcbfc26a024810610f70c636717, retained in downloadable local replay archive; full training regenerates receipt with host-dependent timings. Preserve original before rerun. No protected data.

## Next decision

NFM-01F: preregister a new development-only 64-world sham-calibration study of a frozen E method (no selection on these worlds) with fixed compute/access budget. First quantify objective-certified restart selection on independent geometry-only worlds, comparing fixed three-start with a bounded multistart recipe and honest cost; use independent development worlds and keep a future confirmation population sealed. Improve null instrument or causal contrast if 95/95 sham envelope still exceeds effect. Native integration requires a scalable Jacobian-vector-product sketch, query-matched strong baseline, distinct teacher families, task-causal outcomes and precision/cost gates. MLP remains a cheap practical baseline.
