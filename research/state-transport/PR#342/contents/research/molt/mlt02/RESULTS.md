# MLT-02 hosted development results

Tested source commit: `ff747992393f01fa08a931f273981b1e4af4b3ed`. [Hosted run](https://github.com/MoralityLabAI/BPD/actions/runs/48318940323). All four architecture jobs executed the registered CPU pilot. All four selected a budget; all 12 calibration and 12 development fits completed, all 12 structural checks passed, and 7/12 fresh development fits met clean fidelity. Every root remains in the results, including the five fidelity misses. All 14 EvalMath decisions were REDESIGN_OR_PILOT_ONLY (no confirmation authorization). The 95/95 distribution-free sham envelope needs at least 59 independent roots; three per arm cannot calibrate it.

| Arm | Selected steps | Fresh fidelity |
|---|---:|---:|
| residual | 1024 | 3/3 |
| molt_r | 1536 | 2/3 |
| molt_kv | 512 | 1/3 |
| umolt | 1024 | 1/3 |

| Arm | Contrast | Donor | Shams | Gain (pp) | Scalars per pair | Reset corruption |
|---|---|---:|---:|---:|---:|---:|
| residual | suffix1 | 0/192 | 0/768 | 0.0000 | 128 | 0 |
| residual | suffix2 | 154/192 | 237/768 | 49.3490 | 256 | 1 |
| residual | suffix4 | 180/192 | 179/768 | 70.4427 | 512 | 0 |
| molt_r | suffix1 | 0/192 | 2/768 | -0.2604 | 128 | 0 |
| molt_r | suffix2 | 146/192 | 249/768 | 43.6198 | 256 | 0 |
| molt_r | suffix4 | 178/192 | 195/768 | 67.3177 | 512 | 0 |
| molt_kv | suffix1 | 7/192 | 4/768 | 3.1250 | 128 | 0 |
| molt_kv | suffix2 | 158/192 | 184/768 | 58.3333 | 256 | 0 |
| molt_kv | suffix4 | 177/192 | 173/768 | 69.6615 | 512 | 0 |
| umolt | suffix1 | 1/192 | 2/768 | 0.2604 | 96 | 0 |
| umolt | suffix2 | 150/192 | 289/768 | 40.4948 | 192 | 1 |
| umolt | suffix4 | 173/192 | 127/768 | 73.5677 | 384 | 0 |
| umolt | suffix4_encoder | 7/192 | 2/768 | 3.3854 | 256 | 4 |
| umolt | suffix4_decoder | 19/192 | 25/768 | 6.6406 | 128 | 1 |

Full-prefix/cache FP64 logit error, identity and full donor replay error, and FP32/FP64 clean argmax disagreement were zero for all 12 development roots on the hosted runner. This is a within-run structural check, not strict cross-host checkpoint replay. Reset corruption counts use the registered score definition. Parameter counts and budgets differ, so cross-arm ordering is descriptive; cuts also differ in physical dose.

## Interpretation
The suffix4 effects are large, including the residual baseline. Suffix1 is effectively absent on these fresh roots: U-MoLT's MLT01 development signal did not reproduce as a large effect under the revised training and roster. The largest observed suffix4 mean is U-MoLT, but the U-MoLT encoder and decoder separate edits have much smaller effects. They use different selected scalar counts, so this does not establish superadditivity or unique causal localization.

The post-registration exact lexical audit (SYMBOLIC_BASELINE.json) finds 0, 48, and 58 donor states out of 64 for suffix cuts 1, 2, and 4. In 55 of 64 pairs, the donor suffix4 contains a reset; on the remaining 9 the lexical audit recovers 3. Only seven disjoint identical-suffix opposite-state pairs exist at suffix4 in the fresh 91-word pool. A larger prospectively generated matched-suffix/no-reset task is therefore the natural redesign. These symbolic calculations do not change the registered endpoints.

## Evidence and replay
The per-arm JSON summaries and selected log lines are committed. Full weights, logits, planner receipts, per-arm manifests and geometry evidence are in the four Actions ZIPs below. Archive digests are the values returned by GitHub's artifact metadata. Retention expires 2027-01-08. The original MLT01 strict replay remains red. MLT02's four hosted jobs each passed their four tests; the locally executed independent roster/symbolic calculations agreed with the registered counts, while no local MoLT fit or checkpoint replay was possible because direct GitHub access from the container was unavailable.

- [mlt02-molt_kv](https://github.com/MoralityLabAI/BPD/actions/runs/48318940323/artifacts/16294745464), 4683322 bytes, sha256:1e10871e4f1264b38bbd4fec8e0398e1d7d05efe62bbeeb45c9afb6eb5635a27
- [mlt02-residual](https://github.com/MoralityLabAI/BPD/actions/runs/48318940323/artifacts/16293487240), 4614725 bytes, sha256:a05c6924899b95f1733c626138d7b885bb2aa2db27e9c8e9a9abdaf7ebd44e38
- [mlt02-molt_r](https://github.com/MoralityLabAI/BPD/actions/runs/48318940323/artifacts/16293382365), 4588983 bytes, sha256:2763cbb5474b07249b95f9348575f61a60cce1893bc381dd49838a9ffc049c15
- [mlt02-umolt](https://github.com/MoralityLabAI/BPD/actions/runs/48318940323/artifacts/16292682753), 6073711 bytes, sha256:5360171f92e2252ef639029ba1e76bf21d18b2c042a298e9ab0eacc8ffe58844

Reproduction instructions are in README.md. The result-only commit is skipped by CI to avoid rerunning the four registered jobs. Its parent is the tested source commit. No sealed confirmation or larger model experiment was run.
