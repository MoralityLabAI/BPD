# FDN-06: L-state donor transport, CPU development

## Decision

**Stop scaling this donor-versus-scalar contrast.** The registered primary mean was **-3.4505 percentage points**, below both zero and the +10 pp advancement threshold: donor L reached 475/3072 I/X counterfactual endpoints (15.46%) and scalar L reached 581/3072 (18.91%). Three model roots favored donor and nine favored scalar; paired donor gains/losses were 130/236. This is a 12-root development result, not evidence of equivalence or a general impossibility of L-state transport.

The relevant failure is downstream behavioral delivery: nearest opposite-bit donor L direction did not reproduce the desired counterfactual more effectively than the scalar at the same per-token chord. This is not explained by a failed registered geometry certificate: H was held exactly equal for the L-only arms, radii and per-token chords were checked after FP32 cast, and maximum recorded constrained certificate error was 2.862e-6 against 1e-4. The audit independently reconciled the recorded certificates and logits; it did not recompute model states. The outcome does not identify a unique causal reason for the shortfall. Donor versus scalar differed by 9 identity endpoints and 97 flip endpoints (169 vs 178 and 306 vs 403 respectively).

## Controls and finite outcomes

Each of 12 independently fitted model/symbol environments used the same fixed two-state unary algebra, 128 length-three prefixes, and all 20 registered one-/two-step continuations. Prefixes, continuations and arms are repeated measures. I/X has 3072 endpoints; both I/X, all reversible, and full-signature have 1536 prefixes; reset has 21,504 endpoints. Full donor moves H and L and is an unmatched diagnostic, not an upper bound.

| Arm | I/X target /3072 | Both I/X /1536 | All 6 reversible /1536 | Reset correct /21504 | Complete signature /1536 |
| --- | ---: | ---: | ---: | ---: | ---: |
| clean | 98 | 2 | 1 | 21348 | 1 |
| donor_L | 475 | 54 | 25 | 21444 | 25 |
| scalar_L | 581 | 62 | 20 | 21415 | 20 |
| learned_L | 898 | 63 | 12 | 21336 | 12 |
| samebit_L | 159 | 2 | 1 | 21319 | 1 |
| donor_full | 2855 | 1319 | 1038 | 21330 | 1038 |
| donor45_L | 185 | 20 | 4 | 21441 | 4 |
| sham45_L | 102 | 4 | 2 | 21336 | 2 |
| common_L | 129 | 5 | 1 | 21373 | 1 |
| common_L_sham | 96 | 3 | 1 | 21343 | 1 |
| common_H | 116 | 7 | 2 | 21358 | 2 |
| common_H_sham | 82 | 7 | 2 | 21336 | 2 |
| sham0 | 201 | 7 | 3 | 21338 | 3 |
| sham1 | 209 | 7 | 2 | 21336 | 2 |
| sham2 | 191 | 5 | 0 | 21332 | 0 |
| sham3 | 179 | 6 | 4 | 21344 | 4 |

Donor L exceeded each random L sham (179–209/3072) and the same-bit donor direction (159/3072), so the descriptive sham veto passed. It recovered 118 and corrupted 22 reset endpoints relative to clean, a net +96/21504; even gross corruption was 0.102% of reset endpoints, below 5 pp. The reset veto passed, but the negative primary prevents advancement. The unmatched full donor scored 2855/3072 I/X, while L-only donor scored 475/3072 and got the full 20-word signature on 25/1536 prefixes. This supports partial causal L sensitivity, not complete transfer of the donor's computational state.

The learned L direction reached 898/3072 I/X (29.23%) against scalar L's 581/3072, an exploratory +10.32 pp secondary difference. Its identity/flip counts were 230/668 and it had only 63/1536 both-I/X and 12/1536 full-signature successes. It is a train-fitted, oracle-signed direction and was not the registered primary; it does not establish transport or justify selecting a confirmation target from these data.

## Equal absolute-dose H/L localization

The registered common-chord mean was 1.34572 per token; donor-arm L chord mean was 5.58089. At the common absolute chord, scalar L scored 129/3072 versus its own sham 96/3072 (+1.074 pp), while head-null H scored 116/3072 versus its own sham 82/3072 (+1.107 pp). These small descriptive contrasts do not separate H and L roles or rule out distributed mechanisms. The common dose is smaller than the donor dose, and only the registered instruments were compared.

## Resolution and compute decision

The pinned EvalMath preflight ran with `--report --strict`, **exit 2**, yielding `NO_POSITIVE_PILOT_SIGNAL` and a blocked statistical gate. One primary comparison, minimum meaningful effect 10 pp, 1/256 resolution and 12 independent pilot roots were registered. The largest observed absolute within-root sham contrast was 14.0625 pp; it is not a calibrated 95th-percentile floor. A 95/95 sample-maximum tolerance bound would require at least 59 independent sham worlds. Estimated normal-based resolution and power in the report are planning aids, not confirmation.

Do not scale this donor contrast or expand to two-bit algebra. Any next study should first specify a new mathematical or delivery hypothesis that addresses why source-nearest L direction underperforms the scalar while the train-fitted direction improves marginal I/X yet rarely realizes both outcomes. If a newly registered unary primary later clears its controls, propose fresh independent sham calibration before any separately authorized confirmation.

## Provenance and verification

Starting full-checkout commit `69a956234e66e8746a22b370992202ce3f795321`; FDN-06 source Git blob `0559dec9cd1dc81060cdc760c72cc4913c8a938f`, test blob `1ad7c255bc33e6123b1e7a3fb5b471dd89ade7e3`. Windows Python 3.12.5, PyTorch 2.10.0+cpu, NumPy 2.5.5, one Torch thread, CUDA disabled; 128 optimizer updates per development root. The smoke seed 1261199 used eight updates and was excluded. The same-host run and replay have identical 12 weight hashes, root metrics, and raw NPZ SHA-256 hashes; wall time is excluded. Independent score audit reconciled 491,520 model endpoints against raw logits and independently constructed two-state labels. The separate exact algebra audit verified four transformations, all 16 compositions and the 6/14 word split. Neither is a cross-host replay.

Full-checkout Windows unit tests: 3/3 passed, exit 0. Smoke, main, replay and score audit: exit 0. A first WSL unit attempt encountered severe disk stalls; all three tests printed OK, but it was terminated during shutdown and exited 143. Its log and exit are retained and it was not used as a clean test pass. Hosted checks at the starting commit included successful CodeQL checks, but no hosted FDN-06 test or training run was observed. This report does not assert hosted or cross-host reproduction. No GPU, remote inference, pretrained weights, confirmation cohort, or merge was used.

Raw NPZs and complete logs remain on approved local D: storage; [raw SHA-256 manifest](results/raw-manifest.json) records their paths and hashes and is not a backup. [Primary receipt](results/receipt.json) · [Replay receipt](results/replay-receipt.json) · [Audit](results/audit.json) · [EvalMath report](results/preflight-report.json) · [Pilot input](results/pilot.json) · [Algebra check](results/algebra-check.json).

To replay from a full checkout with a CPU PyTorch/NumPy environment, run the four commands in [README.md](README.md) to fresh output directories, then run the pinned EvalMath `bc45006d675378ab963aae42dd3270939e25e150` preflight with `--report --strict` and retain its exit status. Arrange the run and replay directories under a common parent named `fdn06` and `fdn06-replay`; invoke `python research/bpd_foundations/fdn06/audit_receipt.py <parent>` on a copy without an existing `audit.json`. Compare raw and weight hashes only for a same-host, same-environment replay; report cross-host differences rather than assuming bit identity.
