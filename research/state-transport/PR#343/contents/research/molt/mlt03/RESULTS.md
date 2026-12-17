# MLT-03 hosted matched-suffix development results

**Verdict: REDESIGN_OR_PILOT_ONLY.** Tested source commit `6ea418796b7e2fcb89d5c271f16796aa3f526342`. [Hosted run](https://github.com/MoralityLabAI/BPD/actions/runs/48321408308) completed successfully for all four architectures. Twelve fresh trained roots, three per architecture, identical 3072-step budgets. Every root passed the four-role fidelity and structural gates. No confirmation roots authorized or trained.

The exact lexical replacement control is 0/64 at suffix1, suffix2, suffix4; all four histories per quartet share the final three reversible operations and READ, plus initial bit. Development pairs use 256 distinct heads; training, calibration, development reserve partitions contain 544, 160, 320 heads. Head splits are disjoint. The continuation set contains 20 words, six reversible and fourteen reset-containing. The primary effect is all20 exact donor signature rate minus its geometry-matched same-state-direction control rate.

| Arm | Cut | Donor /192 | Guided /192 | Random /768 | Raw same /192 | Alternate /192 | Guided gain pp | Random gain pp | Scalars | Reset corruption |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| residual | 1 | 0 | 0 | 0 | 0 | 0 | 0.0000 | 0.0000 | 128 | 0 |
| residual | 2 | 9 | 2 | 2 | 0 | 8 | 3.6458 | 4.4271 | 256 | 0 |
| residual | 4 | 144 | 74 | 280 | 0 | 146 | 36.4583 | 38.5417 | 512 | 0 |
| molt_r | 1 | 0 | 0 | 0 | 0 | 0 | 0.0000 | 0.0000 | 128 | 0 |
| molt_r | 2 | 13 | 5 | 11 | 0 | 9 | 4.1667 | 5.3385 | 256 | 0 |
| molt_r | 4 | 136 | 50 | 261 | 0 | 140 | 44.7917 | 36.8490 | 512 | 0 |
| molt_kv | 1 | 0 | 0 | 0 | 0 | 0 | 0.0000 | 0.0000 | 128 | 0 |
| molt_kv | 2 | 34 | 4 | 12 | 0 | 37 | 15.6250 | 16.1458 | 256 | 0 |
| molt_kv | 4 | 153 | 47 | 242 | 0 | 158 | 55.2083 | 48.1771 | 512 | 2 |
| umolt | 1 | 1 | 0 | 1 | 0 | 1 | 0.5208 | 0.3906 | 96 | 0 |
| umolt | 2 | 62 | 10 | 66 | 0 | 72 | 27.0833 | 23.6979 | 192 | 0 |
| umolt | 4 | 176 | 38 | 135 | 0 | 175 | 71.8750 | 74.0885 | 384 | 0 |

All three U-MoLT suffix4 seed effects are 47/64, 46/64, 45/64, yielding +71.875 pp. Alternate opposite donor succeeds on 175/192, raw same-state donor on 0/192. U-MoLT preserves previously correct reset outcomes at all cuts. The residual baseline also carries earlier history information. The experiment rules out a change in the literal copied suffix, but cannot distinguish a compact bit representation from a distributed representation of earlier operations. Same-state and alternate raw swaps use different physical doses. The guided projection can leave the natural cache manifold. Differences between architectures are descriptive; their parameter counts and cache widths differ. All 12 seeds, including all per-role clean errors, remain in the denominator.

## Resolution and scope

Independent units are three trained model seeds per architecture (paired across arms). 64 quartets and 20 continuations are repeated measurements. Family of 24 registered matched comparisons; minimum scientifically meaningful effect 10 pp, target 25 pp, measurement resolution 1/256, alpha .05. Three roots cannot estimate a distribution-free 95/95 sham envelope; at least 59 are needed even for the maximum statistic. Strict EvalMath returns REDESIGN_OR_PILOT_ONLY for all 24 contrasts. Conditional normal-power planning below is based on the uncalibrated floor and does not grant authorization. The minimum all-positive exact family-adjusted sign-test root count is nine.

| Arm | Suffix4 guided root effects | Observed worst sham (pp) | Conditional roots for 80% power |
|---|---|---:|---:|
| residual | 32/64, 15/64, 23/64 | 64.06 | 13 |
| molt_r | 38/64, 18/64, 30/64 | 59.38 | 17 |
| molt_kv | 33/64, 40/64, 33/64 | 51.56 | 9 |
| umolt | 47/64, 46/64, 45/64 | 29.69 | 9 |

A next development study can fit a compact shared direction on disjoint fit quartets and compare against the same-state-direction sham on fresh matched-suffix worlds, with rank and actual dose controlled. A separate prospective calibration across independent roots is needed before any sealed confirmation.

## Verification and archive handling

All four hosted jobs passed their four tests and registered runs. The full/cache public FP64-forward logits for recipient/donor, identity and full donor cache replay all match exactly. FP32/FP64 clean recipient/donor argmax changes are zero. Same/alternate clean predictions are cached-only; no cross-host model replay was performed. Local exact roster enumeration independently agrees with the hosted task audit. The local container could not resolve github.com, so it did not run native model training.

All four original archive ZIPs were downloaded via the GitHub connector. Their actual SHA-256 values equal the published metadata. Local independent readout audit verified every one of 208 manifest-listed files, reconstructed the exact truth independently, verified the donor/recipient all20 counts and reset recovery/corruption for all 360 condition groups (460800 predictions, 3686400 full-head logits), and independently matched all 72 root-level contrasts. The guided norm/displacement receipts give maximum relative radius error 1.2457253188085536e-13 and displacement error 7.111394195631178e-14. There were 17,280 guided component-case blocks, 4,608 zero-dose identical endpoints, 12,672 actual guided directions, zero fallbacks or radial degeneracies. Geometry was rechecked from the serialized norm receipts, not from replayed raw caches. The original archived manifest schema string is inherited from the MLT02 helper; the original bytes are preserved. The result-only commit does not trigger retraining.

```sh
python research/molt/mlt03/audit_archive.py mlt03-residual.zip mlt03-molt_r.zip mlt03-molt_kv.zip mlt03-umolt.zip --expected research/molt/mlt03/results/EXPECTED_ARCHIVES.json
python research/molt/mlt03/audit_geometry.py mlt03-residual.zip mlt03-molt_r.zip mlt03-molt_kv.zip mlt03-umolt.zip
```

The raw ZIPs are held in GitHub Actions storage (expiry January 8, 2027); their bytes are verified and the immutable digests, score summaries, source and audit receipts are committed. Direct binary upload from the container to Git is blocked by unavailable GitHub network access; the connector supports binary blobs only via inline base64, which is impractical for the 19 MB of archives. The user can preserve the downloaded full raw bundle separately.

- [mlt03-molt_kv](https://github.com/MoralityLabAI/BPD/actions/runs/48321408308/artifacts/16294658251), 4831901 bytes, sha256:ae5e266a144089477eb6f7f26993b7e3f619ad833007f141994958d43fda05f2
- [mlt03-residual](https://github.com/MoralityLabAI/BPD/actions/runs/48321408308/artifacts/16294189234), 4788586 bytes, sha256:fa5e27013e8f4fc0ca2422937a3bf6ca2e7bd7d3564f18c0e90a008a94e7a742
- [mlt03-umolt](https://github.com/MoralityLabAI/BPD/actions/runs/48321408308/artifacts/16293859341), 4721206 bytes, sha256:62070045544ba86d916c64b84f53c5ec28c97d5530ae6656d64e700b37c55853
- [mlt03-molt_r](https://github.com/MoralityLabAI/BPD/actions/runs/48321408308/artifacts/16293549333), 4806960 bytes, sha256:66a64323bde35a96cf6d6c02d36b08060eef65819144beb670d9a2260b48a1e8
