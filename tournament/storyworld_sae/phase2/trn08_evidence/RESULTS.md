# TRN-08 native Inkling pilot

## Scope and primary result

Actual Inkling-2-Mini activations and site-17 BPD component-3 writes were used. The primary joint BPD–SAE versus equal-supervision random-source learned comparison ties on root-balanced top-one at both label budgets. This eight-root development pilot does not establish equivalence or a scientific mechanism.

| Entrant | +8 top-1 | +8 top-10 | +8 NLL | +32 top-1 | +32 top-10 | +32 NLL |
|---|---:|---:|---:|---:|---:|---:|
| raw__dense | 0.3750 | 0.5625 | 18.9869 | 0.5000 | 1.0000 | 1.7205 |
| raw__learned | 0.4375 | 0.6875 | 15.2130 | 0.2500 | 0.8750 | 3.6443 |
| joint_bpd__learned | 0.3750 | 0.8125 | 10.7113 | 0.3125 | 1.0000 | 2.6495 |
| joint_random_source__learned | 0.3750 | 0.8125 | 8.0723 | 0.3125 | 0.8750 | 2.8992 |
| clean_supervised__learned | 0.4375 | 0.7500 | 11.1985 | 0.3125 | 0.8750 | 4.3157 |
| sae__learned | 0.4375 | 0.7500 | 10.9754 | 0.3125 | 0.8750 | 5.4906 |
| joint_bpd__head_fixed | 0.3750 | 0.8125 | 2.0977 | 0.3125 | 0.8125 | 1.9214 |
| joint_random_source__head_fixed | 0.3750 | 0.8125 | 2.0740 | 0.3125 | 0.8125 | 1.9195 |

The +8 primary root contrast has one win, two losses and five ties, mean 0; at +32 all eight root-averaged contrasts tie. At +8 and +32 the BPD learned lens scores 0.0625 below and above raw learned, respectively. The dense raw entrant scores 0.50 at +32 compared with 0.3125 for the primary BPD entrant. The per-root and per-visit arrays and all entrant-versus-reference comparisons are in the aggregate JSON.

## Same-capture logit and coda baselines

The native soft-capped ordinary logit lens has top-one/top-ten 0/0 on these 16 root-visit observations. On independently repeated captures, which matched the evaluation residuals exactly, the earlier uncapped ordinary logit readout had top-one/top-ten 0/0; native full-sequence coda and its 50:50 probability blend with uncapped logit had top-one 0 and top-ten 0.0625. The coda/mixture NLLs are computed from their uncapped conventions and are not directly interchangeable with the soft-capped head NLL above. Three ordinary-logit ordered top-ten lists differed across batch/readout conventions, with identical top-ten sets; one changed the leading token.

## Atlas usage controls

With frozen weights, zeroing both map coordinates and descriptors changed zero of 16 top-one predictions for either primary entrant at either budget; it changed ordered top-ten lists in 2/6 root-visits for BPD/random at +8 and 1/2 at +32. Unaltered head-only replay reproduced every primary top-ten list and NLL exactly. Zeroing descriptors alone likewise changed no aggregate top-one score.

Retraining the same BPD and random-source architectures with all atlas inputs zeroed, the same roots, seed, 120 steps and batch four yielded 0.4375 top-one at +8 and 0.375 at +32 for both. These controls retain 150,160 stored scalars, of which 1,624 input weights are inactive. This is a small-sample indication that the atlas did not improve the primary readout, not a proof that no information is encoded by the maps.

## Native capture and training

Eight map-discovery roots, 32 separate lens-training roots and eight separate evaluation roots were generated. Source visit 17 writes occurred at the actual layer-17 query output; later residual reads were visits 29 and 41. Component 3 and nominal L2 8 were chosen from an exposed engineering root after an L2 0.1 BF16 delivery failure; random-source main edits had the same dose. Smaller signed probes used nominal L2 6. All eight discovery panels, four signed main rows each, passed full-vector delivery and zero-sham checks. The raw archives, source receipts, finite centered native logit targets, SAE/semantic descriptors and individual failure receipts are preserved. Independent replay recomputed all 32 signed rows; maximum logit/probability discrepancy was 1.23e-7 and all zero shams matched.

A single checkpoint, rank four, seed 111, batch four and 120 updates were used for all 16 fits. Stored scalar counts range from 150,160 to 150,859; the two primary learned entrants both have 150,160. Learned output-chart max orthogonality error was 1.13e-06. The maximum relative residual correction for the learned primary BPD entrant was 1.9552 at +8 and 1.9585 at +32 against the hard cap 2; several corrections approach that cap.

The 56 planned cases were independently parsed and solved, and prompt, native token and label identities checked. The local task set contains pointer chains, Boolean relays, symbolic arithmetic and relational lineages. It does not yet cover the entire requested storyworld/action, permutation, counterfactual or grammar-holdout roster. One free hosted Inkling storyworld with a changed payoff configuration produced four oracle-exact answers and two complete secret endings, one after an actual inspection; the switch configuration and grammar had appeared previously. The separate original hosted world was also exposed.

## Resolution and limitations

The new root-level EvalMath preflight is `REDESIGN_OR_PILOT_ONLY`: heldout_unsealed, independence_unverified, sham_quantile_uncalibrated, pilot_effect_not_above_mechanistic_variation_floor, confirmation_underpowered. The recorded random-source-versus-raw control contrast is not an independently calibrated sham repeat. Four task grammars and eight evaluation roots, one model checkpoint, one seed, two visits, one selected component, no calibration split and no untouched grammar holdout limit the conclusions. The prior 72 contest roots were not used in this local tournament. No rank-8/16 extension is warranted by the tied primary pilot.

Full per-visit, family, root, correction-radius, chart-drift and output-orthogonality receipts are in `native-tournament/evaluation-results/aggregate.json`; saved maps and checkpoints are in `native-tournament/frozen/`.

## Held-out effect prediction

Four additional disjoint roots (one per task family) supplied signed component and matched random-source effects after the lens freeze. Their 16 signed rows all passed admission, zero shams were exact, and the raw bank and all 16 saved effect-prediction MSEs replayed independently. Relative MSE uses the root-weighted zero-prediction MSE as denominator (zero reference = 1). At visits 29 / 41, the BPD learned lens scored 1.0991 / 1.1066 at +8 and 1.1348 / 1.0269 at +32. The matched random-source learned lens scored 1.1569 / 1.1559 and 1.1006 / 1.0443 respectively. Neither primary predictor beats zero at either visit on this held-out bank. The effect run used a separately hashed orchestration adapter; model, factor bank, source/read sites, hook code and checkpoint identities were checked against the frozen run. Four roots do not calibrate a population sham envelope.

## Resources and custody

The initial discovery/capture process ran 1,375.7 seconds before the heartbeat-lock interruption; its verified resume, including 16 fits and evaluation capture, ran 479.8 seconds. Their sampled process-tree RSS peaks were 2.10 and 2.40 GiB, respectively. The successful resume reported a PyTorch peak of 4,043,770,880 allocated and 4,137,680,896 reserved CUDA bytes; sampled device-wide GPU use peaked at 4,260 MiB. The coda run took 208.2 seconds; the four-root held-out effect run took 614.2 seconds. The original BF16 engineering run used the old memory-mapped reader and peaked at 11,350,228,992 sampled process-tree RSS bytes. Supervisors recorded zero reported GPU use after each completed process. Frozen maps and checkpoints occupy about 25.9 MiB; the eight discovery raw panel archives occupy about 110.8 MiB. These numbers are measured per process/run, not additive simultaneous peaks. Per-step timing was not recorded.

The saved source-lock bytes are Windows CRLF and are included explicitly. The resume preserves the initial interrupted 11-root capture, source and failure receipts; two early training roots independently replayed exactly. See `REPRODUCTION.md` for source-lock, tokenizer, preflight and offline audit commands. All experiments are local development evidence; no contest qualification or submission is represented here.
